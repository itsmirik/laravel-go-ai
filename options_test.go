package ai_test

import (
	"context"
	"errors"
	"strings"
	"testing"
	"time"

	"go.laravel.com/httpclienttest"

	ai "github.com/itsmirik/laravel-go-ai"
)

// historyAgent loads its own conversation.
type historyAgent struct{ err error }

func (historyAgent) Instructions() string { return "Remember." }
func (a historyAgent) Messages(context.Context) ([]ai.Message, error) {
	return []ai.Message{ai.UserMessage("My name is Mirik."), ai.AssistantMessage("Hi Mirik.")}, a.err
}

func TestConversationalAgentsSendTheirHistory(t *testing.T) {
	app, fake := fakeProviders(t, "anthropic")
	fake.Respond("api.anthropic.com/*", anthropicText("Mirik."))

	response, err := ai.Prompt(app.Context(), historyAgent{}, "What's my name?")
	if err != nil {
		t.Fatal(err)
	}

	if response.String() != "Mirik." {
		t.Fatalf("text = %q", response)
	}
	if messages := requestBody(t, fake, 0)["messages"].([]any); len(messages) != 3 {
		t.Fatalf("messages = %v", messages)
	}
}

func TestConversationalAgentErrors(t *testing.T) {
	app, _ := fakeProviders(t, "anthropic")

	if _, err := ai.Prompt(app.Context(), historyAgent{err: errors.New("db down")}, "Hi"); err == nil || err.Error() != "db down" {
		t.Fatalf("err = %v", err)
	}
	_, err := ai.Prompt(app.Context(), historyAgent{}, "Hi", ai.WithMessages(ai.UserMessage("Hi")))
	if err == nil || !strings.Contains(err.Error(), "WithMessages") {
		t.Fatalf("err = %v", err)
	}
}

func TestPromptOptions(t *testing.T) {
	app, fake := fakeProviders(t, "anthropic")
	fake.Respond("api.anthropic.com/*", httpclienttest.NewSequence(
		anthropicToolUse("t1", "random_number", map[string]any{"min": 1, "max": 2}),
		anthropicToolUse("t2", "random_number", map[string]any{"min": 1, "max": 2}),
	))
	agent := ai.NewAgent("Use tools.").WithOptions(ai.Options{UseCheapestModel: true})

	response, err := ai.Prompt(app.Context(), agent, "Go",
		ai.WithTools(randomNumber), ai.WithMaxSteps(1), ai.WithTimeout(time.Second),
		ai.WithMaxTokens(50), ai.WithTemperature(0.2))
	if err != nil {
		t.Fatal(err)
	}

	if len(response.Steps) != 1 || len(response.ToolCalls()) != 1 || response.Model != "claude-haiku-5-5" {
		t.Fatalf("response = %+v", response)
	}
	body := requestBody(t, fake, 0)
	if body["max_tokens"] != float64(50) || body["tools"] == nil {
		t.Fatalf("body = %v", body)
	}
	if _, ok := body["temperature"]; ok {
		t.Fatal("sent temperature to a model that rejects it")
	}
}

func TestSmartestModelAndSampling(t *testing.T) {
	app, fake := fakeProviders(t, "openai")
	fake.Respond("api.openai.com/*", openAIText("Hi"))
	agent := ai.NewAgent("Be smart.").WithOptions(ai.Options{UseSmartestModel: true})

	response, err := ai.Prompt(app.Context(), agent, "Hi", ai.WithTemperature(0.5), ai.WithMaxTokens(9))
	if err != nil {
		t.Fatal(err)
	}

	if response.Model != "gpt-6.2-astra" {
		t.Fatalf("model = %s", response.Model)
	}
	body := requestBody(t, fake, 0)
	if body["temperature"] != 0.5 || body["max_output_tokens"] != float64(9) {
		t.Fatalf("body = %v", body)
	}
}

func TestChatCompletionsReplaysToolTurns(t *testing.T) {
	app, fake := fakeProviders(t, "deepseek")
	fake.Respond("api.deepseek.com/*", jsonReply(obj{"choices": []obj{{"message": obj{"content": "Ok"}}}}))

	_, err := ai.Prompt(app.Context(), salesCoach{}, "Again", ai.WithTemperature(0.1), ai.WithMaxTokens(5), ai.WithMessages(
		ai.Message{Role: ai.RoleAssistant, ToolCalls: []ai.ToolCall{{ID: "c1", Name: "random_number"}}},
		ai.Message{Role: ai.RoleTool, ToolResults: []ai.ToolResult{{ID: "c1", Name: "random_number", Result: "3"}}},
	))
	if err != nil {
		t.Fatal(err)
	}

	body := requestBody(t, fake, 0)
	messages := body["messages"].([]any)
	call := messages[1].(map[string]any)["tool_calls"].([]any)[0].(map[string]any)["function"].(map[string]any)
	tool := messages[2].(map[string]any)
	if call["arguments"] != "{}" || tool["role"] != "tool" || tool["tool_call_id"] != "c1" {
		t.Fatalf("messages = %v", messages)
	}
	if body["temperature"] != 0.1 || body["max_tokens"] != float64(5) {
		t.Fatalf("body = %v", body)
	}
}

func TestProviderErrorMessages(t *testing.T) {
	app, fake := fakeProviders(t, "openai")
	fake.Respond("api.openai.com/*", httpclienttest.JSON(obj{"error": "plain message"}).WithStatus(400))

	_, err := ai.Prompt(app.Context(), salesCoach{}, "Hi")

	var providerErr *ai.ProviderError
	if !errors.As(err, &providerErr) || providerErr.Status != 400 || err.Error() != "ai: openai returned 400: plain message" {
		t.Fatalf("err = %v", err)
	}
}
