package ai_test

import (
	"strings"
	"testing"

	"go.laravel.com/httpclienttest"

	ai "github.com/itsmirik/laravel-go-ai"
)

// geminiInteraction is a completed Gemini interaction with steps.
func geminiInteraction(steps ...obj) httpclienttest.Response {
	return jsonReply(obj{
		"id": "int_1", "status": "completed", "steps": steps,
		"usage": obj{"total_input_tokens": 9, "total_output_tokens": 4, "total_thought_tokens": 2, "total_cached_tokens": 1},
	})
}

func geminiText(text string) obj {
	return obj{"type": "model_output", "content": []obj{{"type": "text", "text": text}}}
}

func TestGeminiPrompt(t *testing.T) {
	app, fake := fakeProviders(t, "gemini")
	fake.Respond("generativelanguage.googleapis.com/v1beta/interactions", geminiInteraction(geminiText("Ask for the close.")))

	response, err := ai.Prompt(app.Context(), salesCoach{}, "Analyze")
	if err != nil {
		t.Fatal(err)
	}

	if response.Text != "Ask for the close." || response.Model != "gemini-4-hydrogen" {
		t.Fatalf("response = %+v", response)
	}
	if u := response.Usage; u.InputTokens != 9 || u.OutputTokens != 6 || u.CacheReadTokens != 1 {
		t.Fatalf("usage = %+v", u)
	}
	fake.AssertSent(func(r *httpclienttest.Request) bool { return r.Header.Get("x-goog-api-key") == "test-gemini" })
	body := requestBody(t, fake, 0)
	input := body["input"].([]any)[0].(map[string]any)
	if body["system_instruction"] != "You are a sales coach." || body["store"] != false || input["type"] != "user_input" {
		t.Fatalf("body = %v", body)
	}
}

func TestGeminiToolsReplayTheModelsSteps(t *testing.T) {
	app, fake := fakeProviders(t, "gemini")
	fake.Respond("generativelanguage.googleapis.com/*", httpclienttest.NewSequence(
		geminiInteraction(
			obj{"type": "thought", "signature": "sig_1", "summary": []obj{{"type": "text", "text": "thinking"}}},
			obj{"type": "function_call", "id": "call_1", "name": "random_number", "arguments": obj{"min": 1, "max": 5}},
		),
		geminiInteraction(geminiText("It's 7.")),
	))

	response, err := ai.Prompt(app.Context(), toolAgent{tools: []ai.Tool{randomNumber}}, "Pick")
	if err != nil {
		t.Fatal(err)
	}

	if response.Text != "It's 7." || len(response.ToolResults()) != 1 {
		t.Fatalf("response = %+v", response)
	}
	tool := requestBody(t, fake, 0)["tools"].([]any)[0].(map[string]any)
	if tool["type"] != "function" || tool["name"] != "random_number" || tool["parameters"].(map[string]any)["additionalProperties"] != nil {
		t.Fatalf("tool = %v", tool)
	}
	input := requestBody(t, fake, 1)["input"].([]any)
	var kinds []string
	for _, step := range input {
		kinds = append(kinds, step.(map[string]any)["type"].(string))
	}
	if strings.Join(kinds, ",") != "user_input,thought,function_call,function_result" {
		t.Fatalf("input = %v", kinds)
	}
	if input[1].(map[string]any)["signature"] != "sig_1" {
		t.Fatalf("thought = %v", input[1])
	}
	result := input[3].(map[string]any)
	if result["call_id"] != "call_1" || result["result"].([]any)[0].(map[string]any)["text"] != "7" {
		t.Fatalf("function result = %v", result)
	}
}

func TestGeminiRebuildsStepsForStoredMessages(t *testing.T) {
	app, fake := fakeProviders(t, "gemini")
	fake.Respond("generativelanguage.googleapis.com/*", geminiInteraction(geminiText("Sure.")))

	_, err := ai.Prompt(app.Context(), salesCoach{}, "Again", ai.WithMessages(
		ai.UserMessage("Hi"),
		ai.Message{Role: ai.RoleAssistant, Content: "Hello", ToolCalls: []ai.ToolCall{{ID: "c1", Name: "random_number"}}},
		ai.Message{Role: ai.RoleTool, ToolResults: []ai.ToolResult{{ID: "c1", Name: "random_number", Result: "3"}}},
	))
	if err != nil {
		t.Fatal(err)
	}

	input := requestBody(t, fake, 0)["input"].([]any)
	var kinds []string
	for _, step := range input {
		kinds = append(kinds, step.(map[string]any)["type"].(string))
	}
	if strings.Join(kinds, ",") != "user_input,model_output,function_call,function_result,user_input" {
		t.Fatalf("input = %v", kinds)
	}
	if args := input[2].(map[string]any)["arguments"]; args == nil {
		t.Fatalf("function call without arguments: %v", input[2])
	}
}

func TestGeminiStructuredOutput(t *testing.T) {
	app, fake := fakeProviders(t, "gemini")
	fake.Respond("generativelanguage.googleapis.com/*", geminiInteraction(geminiText(`{"feedback":"Good","score":8}`)))

	got, _, err := ai.PromptAs[score](app.Context(), scoringCoach{}, "Score", ai.WithMaxTokens(100))
	if err != nil {
		t.Fatal(err)
	}

	if got.Score != 8 {
		t.Fatalf("got = %+v", got)
	}
	body := requestBody(t, fake, 0)
	format := body["response_format"].(map[string]any)
	if format["mime_type"] != "application/json" || format["schema"] == nil {
		t.Fatalf("response_format = %v", format)
	}
	if body["generation_config"].(map[string]any)["max_output_tokens"] != float64(100) {
		t.Fatalf("generation_config = %v", body["generation_config"])
	}
}

func TestGeminiFailedInteraction(t *testing.T) {
	app, fake := fakeProviders(t, "gemini")
	fake.Respond("generativelanguage.googleapis.com/*", jsonReply(obj{
		"status": "failed", "errors": []obj{{"code": "internal", "message": "Something broke"}},
	}))

	_, err := ai.Prompt(app.Context(), salesCoach{}, "Hi")

	if err == nil || !strings.Contains(err.Error(), "Something broke") {
		t.Fatalf("err = %v", err)
	}
}

func TestGeminiStream(t *testing.T) {
	app, fake := fakeProviders(t, "gemini")
	fake.Respond("generativelanguage.googleapis.com/*", httpclienttest.NewSequence(
		sse(
			obj{"event_type": "step.start", "index": 0, "step": obj{"type": "thought"}},
			obj{"event_type": "step.delta", "index": 0, "delta": obj{"type": "thought_signature", "signature": "sig_2"}},
			obj{"event_type": "step.stop", "index": 0},
			obj{"event_type": "step.start", "index": 1, "step": obj{"type": "function_call", "id": "call_1", "name": "random_number"}},
			obj{"event_type": "step.delta", "index": 1, "delta": obj{"type": "arguments_delta", "arguments": `{"max"`}},
			obj{"event_type": "step.delta", "index": 1, "delta": obj{"type": "arguments_delta", "arguments": `:5}`}},
			obj{"event_type": "step.stop", "index": 1},
			obj{"event_type": "interaction.completed", "interaction": obj{"status": "completed", "usage": obj{"total_input_tokens": 3}}},
		),
		sse(
			obj{"event_type": "step.start", "index": 0, "step": obj{"type": "model_output"}},
			obj{"event_type": "step.delta", "index": 0, "delta": obj{"type": "text", "text": "Se"}},
			obj{"event_type": "step.delta", "index": 0, "delta": obj{"type": "text", "text": "ven"}},
			obj{"event_type": "interaction.completed", "status": "completed", "usage": obj{"total_input_tokens": 5, "total_output_tokens": 2}},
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
	if end.Response.Text != "Seven" || end.Usage.InputTokens != 8 {
		t.Fatalf("end = %+v", end)
	}
	fake.AssertSent(func(r *httpclienttest.Request) bool { return strings.HasSuffix(r.URL, "interactions?alt=sse") })
	input := requestBody(t, fake, 1)["input"].([]any)
	if thought := input[1].(map[string]any); thought["type"] != "thought" || thought["signature"] != "sig_2" {
		t.Fatalf("input = %v", input)
	}
}

func TestGeminiStreamError(t *testing.T) {
	app, fake := fakeProviders(t, "gemini")
	fake.Respond("generativelanguage.googleapis.com/*", sse(
		obj{"event_type": "error", "error": obj{"code": "overloaded", "message": "Server overloaded"}},
	))

	_, err := collect(t, ai.Stream(app.Context(), salesCoach{}, "Hi"))

	if err == nil || !strings.Contains(err.Error(), "Server overloaded") {
		t.Fatalf("err = %v", err)
	}
}
