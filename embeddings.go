package ai

import (
	"cmp"
	"context"
	"fmt"
	"slices"
	"strings"
	"time"

	"go.laravel.com/httpclient"
)

// embeddingsTimeout bounds an embeddings request, as laravel/ai does.
const embeddingsTimeout = 30 * time.Second

// EmbeddingsResponse holds one vector per input, in the inputs' order.
type EmbeddingsResponse struct {
	Embeddings [][]float64
	Usage      Usage
	Provider   string
	Model      string
	// Raw is the provider's HTTP response, or nil for a fake.
	Raw *httpclient.Response
}

// embedRequest is everything an embeddings request sends.
type embedRequest struct {
	provider   string
	config     Provider
	model      string
	inputs     []string
	dimensions int
	timeout    time.Duration
}

// embedder sends an embeddings request to one driver's API.
type embedder func(ctx context.Context, req *embedRequest) (*EmbeddingsResponse, error)

// embedders are the drivers that offer embeddings. OpenAI always takes
// dimensions; compatible servers only when they are set.
var embedders = map[string]embedder{
	"openai":            openAIEmbed(true),
	"openai-compatible": openAIEmbed(false),
	"gemini":            geminiEmbed,
}

// WithDimensions asks [Embed] for vectors of this size.
func WithDimensions(dimensions int) Option {
	return func(o *promptOptions) { o.dimensions = dimensions }
}

// Embed returns vector embeddings for inputs, the counterpart of laravel/ai's
// Embeddings::for($inputs)->generate(). It uses Config.DefaultForEmbeddings
// unless [WithProvider] names another provider, and takes [WithModel],
// [WithDimensions], [WithTimeout], and [WithFailover].
//
//	response, err := ai.Embed(ctx, []string{"Napa Valley has great wine."})
//	vector := response.Embeddings[0]
func Embed(ctx context.Context, inputs []string, opts ...Option) (*EmbeddingsResponse, error) {
	s, err := stateOf(ctx)
	if err != nil {
		return nil, err
	}
	var options promptOptions
	for _, opt := range opts {
		opt(&options)
	}

	targets := append([]Target{{Provider: options.Provider, Model: options.Model}}, options.Failover...)
	var lastErr error
	for _, target := range targets {
		response, err := embedOn(ctx, s, target, slices.Clone(inputs), options)
		if err == nil || !failsOver(err) {
			return response, err
		}
		lastErr = err
	}

	return nil, lastErr
}

// embedOn generates embeddings with one provider, or with the fake when
// tests installed one.
func embedOn(ctx context.Context, s *state, target Target, inputs []string, options promptOptions) (*EmbeddingsResponse, error) {
	name := cmp.Or(target.Provider, s.config.DefaultForEmbeddings, s.config.Default)
	provider, ok := s.config.Providers[name]
	if !ok {
		return nil, fmt.Errorf("ai: no provider is named %q", name)
	}
	model := cmp.Or(target.Model, provider.Models.Embeddings)
	dimensions := cmp.Or(options.dimensions, provider.Models.Dimensions)
	if fake := s.fakes.embeddingsFake(); fake != nil {
		return fake.next(EmbeddingsPrompt{Inputs: inputs, Dimensions: dimensions, Provider: name, Model: model}), nil
	}
	embed, ok := embedders[provider.Driver]
	if !ok {
		return nil, fmt.Errorf("ai: provider %q uses driver %q, which doesn't offer embeddings here", name, provider.Driver)
	}
	if err := checkKey(name, provider); err != nil {
		return nil, err
	}
	if model == "" {
		return nil, fmt.Errorf("ai: provider %q has no embeddings model: choose one with WithModel", name)
	}

	return embed(ctx, &embedRequest{
		provider: name, config: provider, model: model, inputs: inputs, dimensions: dimensions,
		timeout: cmp.Or(options.Timeout, embeddingsTimeout),
	})
}

// checkKey returns an error when provider needs an API key and has none.
func checkKey(name string, provider Provider) error {
	if provider.Key == "" && provider.Driver != "openai-compatible" {
		return fmt.Errorf("ai: provider %q has no API key: set %s", name, provider.KeyEnv)
	}

	return nil
}

type openAIEmbedding struct {
	Index     int       `json:"index"`
	Embedding []float64 `json:"embedding"`
}

type openAIEmbeddingsReply struct {
	Data  []openAIEmbedding `json:"data"`
	Usage struct {
		PromptTokens int `json:"prompt_tokens"`
	} `json:"usage"`
}

// openAIEmbed speaks the /embeddings API of OpenAI and compatible servers.
func openAIEmbed(alwaysDimensions bool) embedder {
	return func(ctx context.Context, req *embedRequest) (*EmbeddingsResponse, error) {
		body := map[string]any{"model": req.model, "input": req.inputs}
		if alwaysDimensions || req.dimensions > 0 {
			body["dimensions"] = req.dimensions
		}
		client := httpclient.Headers(req.config.Headers).Timeout(req.timeout).JSON(body)
		if req.config.Key != "" {
			client = client.Token(req.config.Key)
		}
		res, err := client.Post(ctx, req.config.URL+"/embeddings")
		if err := providerError(req.provider, res, err); err != nil {
			return nil, err
		}
		reply, err := res.JSON[openAIEmbeddingsReply]()
		if err != nil {
			return nil, err
		}
		data := slices.SortedFunc(slices.Values(reply.Data), func(a, b openAIEmbedding) int { return a.Index - b.Index })
		embeddings := make([][]float64, 0, len(data))
		for _, item := range data {
			embeddings = append(embeddings, item.Embedding)
		}

		return &EmbeddingsResponse{
			Embeddings: embeddings, Usage: Usage{InputTokens: reply.Usage.PromptTokens},
			Provider: req.provider, Model: req.model, Raw: res,
		}, nil
	}
}

type geminiEmbeddingsReply struct {
	Embeddings []struct {
		Values []float64 `json:"values"`
	} `json:"embeddings"`
	UsageMetadata struct {
		PromptTokenCount int `json:"promptTokenCount"`
	} `json:"usageMetadata"`
}

// geminiEmbed speaks Gemini's batchEmbedContents API.
func geminiEmbed(ctx context.Context, req *embedRequest) (*EmbeddingsResponse, error) {
	model := strings.TrimPrefix(req.model, "models/")
	requests := make([]map[string]any, 0, len(req.inputs))
	for _, input := range req.inputs {
		request := map[string]any{"model": "models/" + model, "content": map[string]any{"parts": []map[string]any{{"text": input}}}}
		if req.dimensions > 0 {
			request["outputDimensionality"] = req.dimensions
		}
		requests = append(requests, request)
	}
	res, err := httpclient.Headers(map[string]string{"x-goog-api-key": req.config.Key}).
		Headers(req.config.Headers).
		Timeout(req.timeout).
		JSON(map[string]any{"requests": requests}).
		Post(ctx, req.config.URL+"/models/"+model+":batchEmbedContents")
	if err := providerError(req.provider, res, err); err != nil {
		return nil, err
	}
	reply, err := res.JSON[geminiEmbeddingsReply]()
	if err != nil {
		return nil, err
	}
	embeddings := make([][]float64, 0, len(reply.Embeddings))
	for _, item := range reply.Embeddings {
		embeddings = append(embeddings, item.Values)
	}

	return &EmbeddingsResponse{
		Embeddings: embeddings, Usage: Usage{InputTokens: reply.UsageMetadata.PromptTokenCount},
		Provider: req.provider, Model: model, Raw: res,
	}, nil
}
