package ai_test

import (
	"testing"

	laravel "go.laravel.com"
	"go.laravel.com/httpclienttest"
	"go.laravel.com/laraveltest"

	ai "github.com/itsmirik/laravel-go-ai"
)

// newApp starts a test application with the AI package installed. Each change
// adjusts the package's configuration first, such as the default provider.
func newApp(t *testing.T, changes ...func(cfg *ai.Config)) *laraveltest.Client {
	t.Helper()
	pkg := ai.New()
	for _, change := range changes {
		pkg = pkg.Configure(change)
	}
	options := laravel.Options{Config: laraveltest.Config(), Packages: []laravel.Package{pkg}}

	return laraveltest.New(t, options)
}

// withDefault gives every provider the tests use an API key and makes provider
// the default.
func withDefault(provider string) func(cfg *ai.Config) {
	return func(cfg *ai.Config) {
		cfg.Default = provider
		for name, p := range cfg.Providers {
			p.Key = "test-" + name
			cfg.Providers[name] = p
		}
	}
}

// fakeProviders starts a test application whose default provider is provider
// and fakes its HTTP client.
func fakeProviders(t *testing.T, provider string) (*laraveltest.Client, *httpclienttest.Fake) {
	t.Helper()
	app := newApp(t, withDefault(provider))

	return app, httpclienttest.New(app)
}

// anthropicText is an Anthropic Messages API reply with text.
func anthropicText(text string) httpclienttest.Response {
	return httpclienttest.JSON(map[string]any{
		"id": "msg_1", "type": "message", "role": "assistant", "model": "claude-sonnet-5-5",
		"content":     []map[string]any{{"type": "text", "text": text}},
		"stop_reason": "end_turn",
		"usage":       map[string]int{"input_tokens": 10, "output_tokens": 5},
	})
}

// anthropicToolUse is an Anthropic reply that calls a tool.
func anthropicToolUse(id, name string, input map[string]any) httpclienttest.Response {
	return httpclienttest.JSON(map[string]any{
		"id": "msg_1", "type": "message", "role": "assistant", "model": "claude-sonnet-5-5",
		"content":     []map[string]any{{"type": "tool_use", "id": id, "name": name, "input": input}},
		"stop_reason": "tool_use",
		"usage":       map[string]int{"input_tokens": 20, "output_tokens": 7},
	})
}

// openAIText is an OpenAI Responses API reply with text.
func openAIText(text string) httpclienttest.Response {
	return httpclienttest.JSON(map[string]any{
		"id": "resp_1", "object": "response", "model": "gpt-6.2-sol", "status": "completed",
		"output": []map[string]any{{
			"type": "message", "role": "assistant",
			"content": []map[string]any{{"type": "output_text", "text": text}},
		}},
		"usage": map[string]int{"input_tokens": 12, "output_tokens": 4},
	})
}

// openAIFunctionCall is an OpenAI reply that calls a function tool.
func openAIFunctionCall(callID, name, arguments string) httpclienttest.Response {
	return httpclienttest.JSON(map[string]any{
		"id": "resp_1", "object": "response", "model": "gpt-6.2-sol", "status": "completed",
		"output": []map[string]any{{
			"type": "function_call", "call_id": callID, "name": name, "arguments": arguments,
		}},
		"usage": map[string]int{"input_tokens": 12, "output_tokens": 4},
	})
}

// requestBody decodes the body of the index-th request the fake recorded.
func requestBody(t *testing.T, fake *httpclienttest.Fake, index int) map[string]any {
	t.Helper()
	records := fake.Recorded()
	if index >= len(records) {
		t.Fatalf("only %d requests were sent, want request %d", len(records), index)
	}
	body, err := records[index].Request.JSON[map[string]any]()
	if err != nil {
		t.Fatalf("decoding request %d: %v", index, err)
	}

	return body
}

// jsonReply is a JSON response with any body.
func jsonReply(body any) httpclienttest.Response { return httpclienttest.JSON(body) }
