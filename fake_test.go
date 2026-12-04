package ai_test

import (
	"strings"
	"testing"

	ai "github.com/itsmirik/laravel-go-ai"
)

type score struct {
	Feedback string `json:"feedback" jsonschema:"What to improve"`
	Score    int    `json:"score" jsonschema:"From 1 to 10"`
}

type scoringCoach struct{}

func (scoringCoach) Instructions() string { return "Score the transcript." }

func TestPromptAsDecodesStructuredOutputFromAnthropic(t *testing.T) {
	app, fake := fakeProviders(t, "anthropic")
	fake.Respond("api.anthropic.com/*", anthropicText(`{"feedback":"Ask for the close.","score":7}`))

	got, response, err := ai.PromptAs[score](app.Context(), scoringCoach{}, "Analyze this")
	if err != nil {
		t.Fatal(err)
	}

	if got.Score != 7 || got.Feedback != "Ask for the close." || response.Text == "" {
		t.Fatalf("got = %+v", got)
	}
	format := requestBody(t, fake, 0)["output_config"].(map[string]any)["format"].(map[string]any)
	properties := format["schema"].(map[string]any)["properties"].(map[string]any)
	if format["type"] != "json_schema" || properties["score"] == nil {
		t.Fatalf("output_config = %v", format)
	}
}

func TestPromptAsAsksOpenAIForAJSONSchema(t *testing.T) {
	app, fake := fakeProviders(t, "openai")
	fake.Respond("api.openai.com/*", openAIText(`{"feedback":"Good","score":9}`))

	got, _, err := ai.PromptAs[score](app.Context(), scoringCoach{}, "Analyze this")
	if err != nil {
		t.Fatal(err)
	}

	if got.Score != 9 {
		t.Fatalf("got = %+v", got)
	}
	format := requestBody(t, fake, 0)["text"].(map[string]any)["format"].(map[string]any)
	if format["type"] != "json_schema" || format["name"] != "schema_definition" {
		t.Fatalf("text.format = %v", format)
	}
}

func TestPromptAsRejectsOutputThatIsntJSON(t *testing.T) {
	app, fake := fakeProviders(t, "anthropic")
	fake.Respond("api.anthropic.com/*", anthropicText("Sure! Here is the score: 7"))

	_, _, err := ai.PromptAs[score](app.Context(), scoringCoach{}, "Analyze this")

	if err == nil || !strings.Contains(err.Error(), "structured output") {
		t.Fatalf("err = %v", err)
	}
}

func TestChatCompletionsProviders(t *testing.T) {
	app, fake := fakeProviders(t, "groq")
	fake.Respond("api.groq.com/openai/v1/chat/completions", jsonReply(map[string]any{
		"choices": []map[string]any{{"finish_reason": "stop", "message": map[string]any{"content": "Hola"}}},
		"usage":   map[string]int{"prompt_tokens": 3, "completion_tokens": 2},
	}))

	response, err := ai.Prompt(app.Context(), salesCoach{}, "Hi")
	if err != nil {
		t.Fatal(err)
	}

	if response.Text != "Hola" || response.Usage.OutputTokens != 2 || response.Model != "openai/gpt-oss-120b" {
		t.Fatalf("response = %+v", response)
	}
	messages := requestBody(t, fake, 0)["messages"].([]any)
	if messages[0].(map[string]any)["role"] != "system" || messages[1].(map[string]any)["content"] != "Hi" {
		t.Fatalf("messages = %v", messages)
	}
}

func TestFakeAgentsAnswerInOrderAndRecordPrompts(t *testing.T) {
	app := newApp(t)
	coach := ai.Fake[salesCoach](app.Context(), "First", "Second")

	first, _ := ai.Prompt(app.Context(), salesCoach{}, "One")
	second, _ := ai.Prompt(app.Context(), salesCoach{}, "Two")
	third, _ := ai.Prompt(app.Context(), salesCoach{}, "Three words here")

	if first.Text != "First" || second.Text != "Second" {
		t.Fatalf("answers = %q, %q", first.Text, second.Text)
	}
	if third.Text != "Fake response for prompt: Three words here" {
		t.Fatalf("default answer = %q", third.Text)
	}
	coach.AssertPrompted(t, "One")
	coach.AssertPromptedTimes(t, 3)
	coach.AssertNotPrompted(t, "Four")
	coach.AssertPromptedFunc(t, func(p ai.FakePrompt) bool { return strings.Contains(p.Prompt, "words") })
}

func TestFakesOnlyAnswerTheirAgent(t *testing.T) {
	app, http := fakeProviders(t, "anthropic")
	http.Respond("api.anthropic.com/*", anthropicText("real"))
	ai.Fake[scoringCoach](app.Context())

	response, err := ai.Prompt(app.Context(), salesCoach{}, "Hi")
	if err != nil || response.Text != "real" {
		t.Fatalf("response = %v, %v", response, err)
	}
	ai.Fake[salesCoach](app.Context()).AssertNeverPrompted(t)
}

func TestFakeStructuredOutput(t *testing.T) {
	app := newApp(t)
	ai.Fake[scoringCoach](app.Context(), score{Score: 87})

	got, _, err := ai.PromptAs[score](app.Context(), scoringCoach{}, "Analyze")
	if err != nil || got.Score != 87 {
		t.Fatalf("got = %+v, %v", got, err)
	}

	got, _, err = ai.PromptAs[score](app.Context(), scoringCoach{}, "Again")
	if err != nil || got != (score{}) {
		t.Fatalf("default structured answer = %+v, %v", got, err)
	}
}

func TestFakeFuncAnswersFromThePrompt(t *testing.T) {
	app := newApp(t)
	ai.FakeFunc[salesCoach](app.Context(), func(p ai.FakePrompt) any { return "Response for: " + p.Prompt })

	response, _ := ai.Prompt(app.Context(), salesCoach{}, "Hello")

	if response.Text != "Response for: Hello" {
		t.Fatalf("text = %q", response.Text)
	}
}

func TestPreventStrayPrompts(t *testing.T) {
	app := newApp(t)
	ai.Fake[salesCoach](app.Context(), "Only one").PreventStrayPrompts()

	if _, err := ai.Prompt(app.Context(), salesCoach{}, "One"); err != nil {
		t.Fatal(err)
	}
	_, err := ai.Prompt(app.Context(), salesCoach{}, "Two")

	if err == nil || !strings.Contains(err.Error(), "without a fake agent response") {
		t.Fatalf("err = %v", err)
	}
}

func TestFakeAssertionsFail(t *testing.T) {
	app := newApp(t)
	coach := ai.Fake[salesCoach](app.Context())
	_, _ = ai.Prompt(app.Context(), salesCoach{}, "One")

	for name, assert := range map[string]func(t testing.TB){
		"prompted":       func(t testing.TB) { coach.AssertPrompted(t, "Two") },
		"times":          func(t testing.TB) { coach.AssertPromptedTimes(t, 2) },
		"not prompted":   func(t testing.TB) { coach.AssertNotPrompted(t, "One") },
		"never prompted": func(t testing.TB) { coach.AssertNeverPrompted(t) },
		"func":           func(t testing.TB) { coach.AssertPromptedFunc(t, func(ai.FakePrompt) bool { return false }) },
	} {
		rec := &recorder{TB: t}
		assert(rec)
		if !rec.failed {
			t.Errorf("%s: assertion passed, want a failure", name)
		}
	}
}

// recorder is a testing.TB that records failures instead of failing.
type recorder struct {
	testing.TB
	failed bool
}

func (r *recorder) Helper()               {}
func (r *recorder) Errorf(string, ...any) { r.failed = true }
func (r *recorder) Fatalf(string, ...any) { r.failed = true }
