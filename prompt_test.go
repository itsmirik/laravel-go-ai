package ai_test

import (
	"context"
	"errors"
	"strings"
	"testing"

	"go.laravel.com/httpclienttest"
	"go.laravel.com/validation"
	"go.laravel.com/validation/rule"

	ai "github.com/itsmirik/laravel-go-ai"
)

type salesCoach struct{}

func (salesCoach) Instructions() string { return "You are a sales coach." }

type randomInput struct {
	Min int `json:"min" jsonschema:"The smallest number"`
	Max int `json:"max" jsonschema:"The largest number"`
}

func (in *randomInput) Rules() validation.Rules {
	return validation.For(in, rule.Field(&in.Max, rule.Required, rule.Max(100)))
}

var randomNumber = ai.NewTool("random_number", "Generates a random number.",
	func(_ context.Context, in randomInput) (string, error) { return "7", nil })

var failing = ai.NewTool("refund", "Refunds an order.",
	func(context.Context, struct{}) (string, error) {
		return "", errors.New("Order 1234 can no longer be refunded.")
	})

type toolAgent struct{ tools []ai.Tool }

func (toolAgent) Instructions() string { return "Use your tools." }
func (a toolAgent) Tools() []ai.Tool   { return a.tools }
func (toolAgent) Options() ai.Options  { return ai.Options{MaxSteps: 3} }

func TestPromptSendsInstructionsAndPromptToAnthropic(t *testing.T) {
	app, fake := fakeProviders(t, "anthropic")
	fake.Respond("api.anthropic.com/v1/messages", anthropicText("Ask for the close."))

	response, err := ai.Prompt(app.Context(), salesCoach{}, "Analyze this transcript")
	if err != nil {
		t.Fatal(err)
	}

	if response.Text != "Ask for the close." {
		t.Fatalf("text = %q", response.Text)
	}
	if response.Usage.InputTokens != 10 || response.Usage.OutputTokens != 5 {
		t.Fatalf("usage = %+v", response.Usage)
	}
	if response.Provider != "anthropic" || response.Model != "claude-sonnet-5-5" {
		t.Fatalf("meta = %s %s", response.Provider, response.Model)
	}
	fake.AssertSent(func(req *httpclienttest.Request) bool {
		return req.HasHeader("x-api-key", "test-anthropic") && req.HasHeader("anthropic-version", "2023-06-01")
	})
	body := requestBody(t, fake, 0)
	if body["system"] != "You are a sales coach." || body["model"] != "claude-sonnet-5-5" || body["max_tokens"] != float64(64000) {
		t.Fatalf("body = %v", body)
	}
	messages := body["messages"].([]any)
	first := messages[0].(map[string]any)
	if first["role"] != "user" {
		t.Fatalf("messages = %v", messages)
	}
}

func TestPromptOptionsOverrideTheAgent(t *testing.T) {
	app, fake := fakeProviders(t, "anthropic")
	fake.Respond("api.openai.com/v1/responses", openAIText("Hi"))

	response, err := ai.Prompt(app.Context(), salesCoach{}, "Hello", ai.WithProvider("openai"), ai.WithModel("gpt-6-luna"))
	if err != nil {
		t.Fatal(err)
	}

	if response.Text != "Hi" || response.Provider != "openai" || response.Model != "gpt-6-luna" {
		t.Fatalf("response = %+v", response)
	}
	fake.AssertSent(func(req *httpclienttest.Request) bool { return req.HasHeader("Authorization", "Bearer test-openai") })
	body := requestBody(t, fake, 0)
	if body["model"] != "gpt-6-luna" || body["instructions"] != nil {
		t.Fatalf("body = %v", body)
	}
	input := body["input"].([]any)
	if input[0].(map[string]any)["role"] != "system" || input[1].(map[string]any)["role"] != "user" {
		t.Fatalf("input = %v", input)
	}
}

func TestToolCallsLoopUntilTheModelAnswers(t *testing.T) {
	app, fake := fakeProviders(t, "anthropic")
	fake.Respond("api.anthropic.com/*", httpclienttest.NewSequence(
		anthropicToolUse("toolu_1", "random_number", map[string]any{"min": 1, "max": 10}),
		anthropicText("Your number is 7."),
	))

	response, err := ai.Prompt(app.Context(), toolAgent{tools: []ai.Tool{randomNumber}}, "Pick a number")
	if err != nil {
		t.Fatal(err)
	}

	if response.Text != "Your number is 7." || len(response.Steps) != 2 {
		t.Fatalf("response = %+v", response)
	}
	if response.Usage.InputTokens != 30 {
		t.Fatalf("usage isn't summed: %+v", response.Usage)
	}
	results := response.ToolResults()
	if len(results) != 1 || results[0].Result != "7" || results[0].Name != "random_number" {
		t.Fatalf("tool results = %+v", results)
	}
	first := requestBody(t, fake, 0)
	tool := first["tools"].([]any)[0].(map[string]any)
	if tool["name"] != "random_number" || tool["input_schema"] == nil {
		t.Fatalf("tools = %v", first["tools"])
	}
	second := requestBody(t, fake, 1)["messages"].([]any)
	last := second[len(second)-1].(map[string]any)
	block := last["content"].([]any)[0].(map[string]any)
	if block["type"] != "tool_result" || block["tool_use_id"] != "toolu_1" || block["content"] != "7" {
		t.Fatalf("tool result message = %v", last)
	}
}

func TestToolFailuresAndInvalidArgumentsGoBackToTheModel(t *testing.T) {
	app, fake := fakeProviders(t, "openai")
	fake.Respond("api.openai.com/*", httpclienttest.NewSequence(
		openAIFunctionCall("call_1", "refund", `{}`),
		openAIFunctionCall("call_2", "random_number", `{"min":1,"max":500}`),
		openAIText("Sorry."),
	))

	response, err := ai.Prompt(app.Context(), toolAgent{tools: []ai.Tool{failing, randomNumber}}, "Refund it")
	if err != nil {
		t.Fatal(err)
	}

	results := response.ToolResults()
	if len(results) != 2 {
		t.Fatalf("tool results = %+v", results)
	}
	if results[0].Result != "The tool call failed: Order 1234 can no longer be refunded." || !results[0].Failed {
		t.Fatalf("failed result = %+v", results[0])
	}
	if !results[1].Failed || results[1].Result == "7" {
		t.Fatalf("invalid arguments reached the tool: %+v", results[1])
	}
	third := requestBody(t, fake, 2)["input"].([]any)
	output := third[len(third)-1].(map[string]any)
	if output["type"] != "function_call_output" || output["call_id"] != "call_2" {
		t.Fatalf("last input = %v", output)
	}
}

func TestMaxStepsStopsTheLoop(t *testing.T) {
	app, fake := fakeProviders(t, "anthropic")
	fake.Respond("api.anthropic.com/*", anthropicToolUse("toolu_1", "random_number", map[string]any{"max": 5}))

	response, err := ai.Prompt(app.Context(), toolAgent{tools: []ai.Tool{randomNumber}}, "Loop")
	if err != nil {
		t.Fatal(err)
	}

	fake.AssertSentCount(3)
	if len(response.Steps) != 3 {
		t.Fatalf("steps = %d", len(response.Steps))
	}
}

func TestUnknownToolIsReportedToTheModel(t *testing.T) {
	app, fake := fakeProviders(t, "anthropic")
	fake.Respond("api.anthropic.com/*", httpclienttest.NewSequence(
		anthropicToolUse("toolu_1", "missing", nil),
		anthropicText("Done"),
	))

	response, err := ai.Prompt(app.Context(), toolAgent{tools: []ai.Tool{randomNumber}}, "Go")
	if err != nil {
		t.Fatal(err)
	}

	if result := response.ToolResults()[0]; !result.Failed {
		t.Fatalf("result = %+v", result)
	}
}

func TestFailoverMovesToTheNextProvider(t *testing.T) {
	app, fake := fakeProviders(t, "openai")
	fake.Respond("api.openai.com/*", httpclienttest.Status(429)).
		Respond("api.anthropic.com/*", anthropicText("From Claude"))

	response, err := ai.Prompt(app.Context(), salesCoach{}, "Hi",
		ai.WithFailover(ai.Target{Provider: "anthropic", Model: "claude-haiku-5-5"}))
	if err != nil {
		t.Fatal(err)
	}

	if response.Text != "From Claude" || response.Provider != "anthropic" || response.Model != "claude-haiku-5-5" {
		t.Fatalf("response = %+v", response)
	}
}

func TestOrdinaryErrorsDontFailOver(t *testing.T) {
	app, fake := fakeProviders(t, "openai")
	fake.Respond("api.openai.com/*", httpclienttest.JSON(map[string]any{"error": map[string]string{"message": "bad input"}}).WithStatus(400)).
		Respond("api.anthropic.com/*", anthropicText("From Claude"))

	_, err := ai.Prompt(app.Context(), salesCoach{}, "Hi", ai.WithFailover(ai.Target{Provider: "anthropic"}))

	var providerErr *ai.ProviderError
	if !errors.As(err, &providerErr) || providerErr.Status != 400 || providerErr.Message != "bad input" {
		t.Fatalf("err = %v", err)
	}
	fake.AssertSentCount(1)
}

func TestRateLimitsAreTypedErrors(t *testing.T) {
	app, fake := fakeProviders(t, "anthropic")
	fake.Respond("api.anthropic.com/*", httpclienttest.Status(429))

	_, err := ai.Prompt(app.Context(), salesCoach{}, "Hi")

	if !errors.Is(err, ai.ErrRateLimited) {
		t.Fatalf("err = %v, want ErrRateLimited", err)
	}
}

func TestMissingKeyIsAClearError(t *testing.T) {
	app := newApp(t, func(cfg *ai.Config) { cfg.Default = "anthropic" })

	_, err := ai.Prompt(app.Context(), salesCoach{}, "Hi")

	if err == nil || !strings.Contains(err.Error(), "ANTHROPIC_API_KEY") {
		t.Fatalf("err = %v", err)
	}
}

func TestPromptWithoutThePackageIsAClearError(t *testing.T) {
	_, err := ai.Prompt(context.Background(), salesCoach{}, "Hi")

	if err == nil || !strings.Contains(err.Error(), "ai.New()") {
		t.Fatalf("err = %v", err)
	}
}

func TestWithMessagesSendsTheHistory(t *testing.T) {
	app, fake := fakeProviders(t, "anthropic")
	fake.Respond("api.anthropic.com/*", anthropicText("Say thanks."))

	_, err := ai.Prompt(app.Context(), salesCoach{}, "What next?", ai.WithMessages(
		ai.UserMessage("Analyze this"),
		ai.AssistantMessage("They never asked for the close."),
	))
	if err != nil {
		t.Fatal(err)
	}

	messages := requestBody(t, fake, 0)["messages"].([]any)
	if len(messages) != 3 || messages[1].(map[string]any)["role"] != "assistant" {
		t.Fatalf("messages = %v", messages)
	}
}

func TestAnonymousAgents(t *testing.T) {
	app, fake := fakeProviders(t, "anthropic")
	fake.Respond("api.anthropic.com/*", anthropicText("Laravel is a framework."))

	response, err := ai.Prompt(app.Context(), ai.NewAgent("You are an expert.", randomNumber), "Tell me about Laravel")
	if err != nil {
		t.Fatal(err)
	}

	if response.Text != "Laravel is a framework." {
		t.Fatalf("text = %q", response.Text)
	}
	if body := requestBody(t, fake, 0); body["system"] != "You are an expert." || body["tools"] == nil {
		t.Fatalf("body = %v", body)
	}
}
