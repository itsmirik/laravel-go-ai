package ai_test

import (
	"encoding/json"
	"strings"
	"testing"

	laravel "go.laravel.com"
	"go.laravel.com/config"
	"go.laravel.com/httpclienttest"
	"go.laravel.com/laraveltest"
	"go.laravel.com/routing"
	"go.laravel.com/web"

	ai "github.com/itsmirik/laravel-go-ai"
)

// sse is a server-sent event stream whose events carry events as JSON data.
func sse(events ...any) httpclienttest.Response {
	var body strings.Builder
	for _, event := range events {
		data, ok := event.(string)
		if !ok {
			encoded, _ := json.Marshal(event)
			data = string(encoded)
		}
		body.WriteString("data: " + data + "\n\n")
	}

	return httpclienttest.Text(body.String()).WithHeader("Content-Type", "text/event-stream")
}

type obj = map[string]any

// anthropicStream is an Anthropic stream that answers with deltas.
func anthropicStream(deltas ...string) httpclienttest.Response {
	events := []any{
		obj{"type": "message_start", "message": obj{"model": "claude-sonnet-5-5", "usage": obj{"input_tokens": 10}}},
		obj{"type": "content_block_start", "index": 0, "content_block": obj{"type": "text", "text": ""}},
	}
	for _, delta := range deltas {
		events = append(events, obj{"type": "content_block_delta", "index": 0, "delta": obj{"type": "text_delta", "text": delta}})
	}
	events = append(events,
		obj{"type": "content_block_stop", "index": 0},
		obj{"type": "message_delta", "delta": obj{"stop_reason": "end_turn"}, "usage": obj{"output_tokens": 5}},
		obj{"type": "message_stop"},
	)

	return sse(events...)
}

// collect runs a stream and returns its events and its first error.
func collect(t *testing.T, stream func(yield func(ai.StreamEvent, error) bool)) ([]ai.StreamEvent, error) {
	t.Helper()
	var events []ai.StreamEvent
	for event, err := range stream {
		if err != nil {
			return events, err
		}
		events = append(events, event)
	}

	return events, nil
}

func types(events []ai.StreamEvent) string {
	names := make([]string, 0, len(events))
	for _, event := range events {
		names = append(names, event.Type)
	}

	return strings.Join(names, ",")
}

func TestStreamAnthropicTextDeltas(t *testing.T) {
	app, fake := fakeProviders(t, "anthropic")
	fake.Respond("api.anthropic.com/*", anthropicStream("Ask for ", "the close."))

	events, err := collect(t, ai.Stream(app.Context(), salesCoach{}, "Analyze"))
	if err != nil {
		t.Fatal(err)
	}

	if got := types(events); got != "stream_start,text_delta,text_delta,stream_end" {
		t.Fatalf("events = %s", got)
	}
	if events[0].Provider != "anthropic" || events[0].Model != "claude-sonnet-5-5" || events[1].Delta != "Ask for " {
		t.Fatalf("events = %+v", events)
	}
	end := events[len(events)-1]
	if end.Response.Text != "Ask for the close." || end.Reason != "end_turn" || end.Usage.InputTokens != 10 || end.Usage.OutputTokens != 5 {
		t.Fatalf("end = %+v, response = %+v", end, end.Response)
	}
	if requestBody(t, fake, 0)["stream"] != true {
		t.Fatal("the request doesn't ask for a stream")
	}
}

func TestStreamAnthropicToolCalls(t *testing.T) {
	app, fake := fakeProviders(t, "anthropic")
	fake.Respond("api.anthropic.com/*", httpclienttest.NewSequence(
		sse(
			obj{"type": "message_start", "message": obj{"usage": obj{"input_tokens": 3}}},
			obj{"type": "content_block_start", "index": 0, "content_block": obj{"type": "tool_use", "id": "toolu_1", "name": "random_number"}},
			obj{"type": "content_block_delta", "index": 0, "delta": obj{"type": "input_json_delta", "partial_json": `{"min":1,`}},
			obj{"type": "content_block_delta", "index": 0, "delta": obj{"type": "input_json_delta", "partial_json": `"max":10}`}},
			obj{"type": "content_block_stop", "index": 0},
			obj{"type": "message_delta", "delta": obj{"stop_reason": "tool_use"}, "usage": obj{"output_tokens": 2}},
		),
		anthropicStream("It's 7."),
	))

	events, err := collect(t, ai.Stream(app.Context(), toolAgent{tools: []ai.Tool{randomNumber}}, "Pick"))
	if err != nil {
		t.Fatal(err)
	}

	if got := types(events); got != "stream_start,tool_call,tool_result,text_delta,stream_end" {
		t.Fatalf("events = %s", got)
	}
	if call := events[1].ToolCall; call.Name != "random_number" || string(call.Arguments) != `{"min":1,"max":10}` {
		t.Fatalf("tool call = %+v", call)
	}
	if result := events[2].ToolResult; result.Result != "7" || result.Failed {
		t.Fatalf("tool result = %+v", result)
	}
	second := requestBody(t, fake, 1)["messages"].([]any)
	if len(second) != 3 {
		t.Fatalf("second request messages = %v", second)
	}
}

func TestStreamOpenAIResponses(t *testing.T) {
	app, fake := fakeProviders(t, "openai")
	fake.Respond("api.openai.com/*", httpclienttest.NewSequence(
		sse(
			obj{"type": "response.output_item.done", "item": obj{"type": "function_call", "call_id": "call_1", "name": "random_number", "arguments": `{"max":5}`}},
			obj{"type": "response.completed", "response": obj{"status": "completed", "usage": obj{"input_tokens": 4, "output_tokens": 1}}},
		),
		sse(
			obj{"type": "response.output_text.delta", "delta": "Seven"},
			obj{"type": "response.completed", "response": obj{"status": "completed", "usage": obj{"input_tokens": 6, "output_tokens": 2}}},
		),
	))

	events, err := collect(t, ai.Stream(app.Context(), toolAgent{tools: []ai.Tool{randomNumber}}, "Pick"))
	if err != nil {
		t.Fatal(err)
	}

	if got := types(events); got != "stream_start,tool_call,tool_result,text_delta,stream_end" {
		t.Fatalf("events = %s", got)
	}
	end := events[len(events)-1]
	if end.Response.Text != "Seven" || end.Usage.InputTokens != 10 || end.Reason != "completed" {
		t.Fatalf("end = %+v", end)
	}
	if requestBody(t, fake, 0)["stream"] != true {
		t.Fatal("the request doesn't ask for a stream")
	}
}

func TestStreamChatCompletions(t *testing.T) {
	app, fake := fakeProviders(t, "groq")
	fake.Respond("api.groq.com/*", httpclienttest.NewSequence(
		sse(
			obj{"choices": []obj{{"delta": obj{"tool_calls": []obj{{"index": 0, "id": "call_1", "function": obj{"name": "random_number", "arguments": `{"max"`}}}}}}},
			obj{"choices": []obj{{"delta": obj{"tool_calls": []obj{{"index": 0, "function": obj{"arguments": `:5}`}}}}, "finish_reason": "tool_calls"}}},
			"[DONE]",
		),
		sse(
			obj{"choices": []obj{{"delta": obj{"content": "Se"}}}},
			obj{"choices": []obj{{"delta": obj{"content": "ven"}, "finish_reason": "stop"}}},
			obj{"choices": []obj{}, "usage": obj{"prompt_tokens": 8, "completion_tokens": 2}},
			"[DONE]",
		),
	))

	events, err := collect(t, ai.Stream(app.Context(), toolAgent{tools: []ai.Tool{randomNumber}}, "Pick"))
	if err != nil {
		t.Fatal(err)
	}

	if got := types(events); got != "stream_start,tool_call,tool_result,text_delta,text_delta,stream_end" {
		t.Fatalf("events = %s", got)
	}
	if string(events[1].ToolCall.Arguments) != `{"max":5}` {
		t.Fatalf("arguments = %s", events[1].ToolCall.Arguments)
	}
	end := events[len(events)-1]
	if end.Response.Text != "Seven" || end.Usage.OutputTokens != 2 || end.Reason != "stop" {
		t.Fatalf("end = %+v", end)
	}
	body := requestBody(t, fake, 0)
	if body["stream"] != true || body["stream_options"].(map[string]any)["include_usage"] != true {
		t.Fatalf("body = %v", body)
	}
}

func TestStreamFailsOverBeforeAnyEvent(t *testing.T) {
	app, fake := fakeProviders(t, "openai")
	fake.Respond("api.openai.com/*", httpclienttest.Status(429))
	fake.Respond("api.anthropic.com/*", anthropicStream("Hi"))

	events, err := collect(t, ai.Stream(app.Context(), salesCoach{}, "Hi", ai.WithFailover(ai.Target{Provider: "anthropic"})))
	if err != nil {
		t.Fatal(err)
	}

	if events[0].Provider != "anthropic" {
		t.Fatalf("events = %+v", events)
	}
}

func TestStreamYieldsProviderErrors(t *testing.T) {
	app, fake := fakeProviders(t, "anthropic")
	fake.Respond("api.anthropic.com/*", sse(
		obj{"type": "message_start", "message": obj{"usage": obj{"input_tokens": 1}}},
		obj{"type": "error", "error": obj{"type": "overloaded_error", "message": "Overloaded"}},
	))

	_, err := collect(t, ai.Stream(app.Context(), salesCoach{}, "Hi"))

	if err == nil || !strings.Contains(err.Error(), "Overloaded") {
		t.Fatalf("err = %v", err)
	}
}

func TestStreamRejectsFailedRequests(t *testing.T) {
	app, fake := fakeProviders(t, "anthropic")
	fake.Respond("api.anthropic.com/*", httpclienttest.JSON(obj{"error": obj{"message": "bad key"}}).WithStatus(401))

	_, err := collect(t, ai.Stream(app.Context(), salesCoach{}, "Hi"))

	if err == nil || !strings.Contains(err.Error(), "bad key") {
		t.Fatalf("err = %v", err)
	}
}

func TestStreamStopsWhenTheCallerStops(t *testing.T) {
	app, fake := fakeProviders(t, "anthropic")
	fake.Respond("api.anthropic.com/*", anthropicStream("a", "b", "c"))

	count := 0
	for range ai.Stream(app.Context(), salesCoach{}, "Hi") {
		count++
		if count == 2 {
			break
		}
	}

	if count != 2 {
		t.Fatalf("count = %d", count)
	}
}

func TestStreamFakedAgents(t *testing.T) {
	app := newApp(t)
	ai.Fake[salesCoach](app.Context(), "Faked answer")

	events, err := collect(t, ai.Stream(app.Context(), salesCoach{}, "Hi"))
	if err != nil {
		t.Fatal(err)
	}

	if got := types(events); got != "stream_start,text_delta,stream_end" || events[1].Delta != "Faked answer" {
		t.Fatalf("events = %+v", events)
	}
}

func TestStreamResponseServesServerSentEvents(t *testing.T) {
	var finished *ai.Response
	pkg := ai.New().Configure(withDefault("anthropic"))
	app := laraveltest.New(t, laravel.Options{
		Config:   laraveltest.Config(),
		Packages: []laravel.Package{pkg},
		Routes: laravel.Routes{Web: func(route *routing.Router, _ *config.Config) {
			route.Get("/chat", func(r *web.Request) *web.Response {
				return ai.StreamResponse(r, salesCoach{}, "Hi", ai.Then(func(response *ai.Response) { finished = response }))
			})
		}},
	})
	httpclienttest.New(app).Respond("api.anthropic.com/*", anthropicStream("Hel", "lo"))

	res := app.Get("/chat")

	if !strings.Contains(res.Header.Get("Content-Type"), "text/event-stream") {
		t.Fatalf("content type = %q", res.Header.Get("Content-Type"))
	}
	if !strings.Contains(res.Body, `"type":"text_delta"`) || !strings.Contains(res.Body, `"delta":"Hel"`) || !strings.HasSuffix(strings.TrimSpace(res.Body), "data: [DONE]") {
		t.Fatalf("body = %s", res.Body)
	}
	if finished == nil || finished.Text != "Hello" {
		t.Fatalf("then got %+v", finished)
	}
}

func TestStreamEventJSON(t *testing.T) {
	event := ai.StreamEvent{Type: "tool_result", ToolResult: &ai.ToolResult{ID: "t1", Name: "lookup", Result: "ok"}}

	encoded, err := json.Marshal(event)
	if err != nil {
		t.Fatal(err)
	}

	var got map[string]any
	_ = json.Unmarshal(encoded, &got)
	if got["type"] != "tool_result" || got["tool_id"] != "t1" || got["tool_name"] != "lookup" || got["result"] != "ok" || got["successful"] != true {
		t.Fatalf("json = %s", encoded)
	}
}
