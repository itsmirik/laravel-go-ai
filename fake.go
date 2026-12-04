package ai

import (
	"context"
	"encoding/json"
	"fmt"
	"reflect"
	"slices"
	"strings"
	"sync"
	"testing"

	"github.com/google/jsonschema-go/jsonschema"
)

// fakePromptWords is how many of the prompt's words a default fake answer
// repeats, as laravel/ai does.
const fakePromptWords = 10

// FakePrompt is a prompt a faked agent received.
type FakePrompt struct {
	Agent  Agent
	Prompt string
}

// AgentFake answers an agent type's prompts in tests and records them. Create
// one with [Fake] or [FakeFunc].
type AgentFake struct {
	mu        sync.Mutex
	responses []any
	respond   func(FakePrompt) any
	prompts   []FakePrompt
	strict    bool
}

// fakes holds the fakes tests install, by agent type.
type fakes struct {
	mu         sync.Mutex
	agents     map[reflect.Type]*AgentFake
	embeddings *EmbeddingsFake
}

func newFakes() *fakes { return &fakes{agents: map[reflect.Type]*AgentFake{}} }

// Fake makes every prompt to agents of type A, in ctx's application, return
// the next of responses instead of calling a provider, the counterpart of
// laravel/ai's SalesCoach::fake(). A response may be a string, a value for
// [PromptAs] to decode, a *[Response], or an error. Once they run out, each
// prompt gets "Fake response for prompt: " and the prompt's first words, or
// the zero value from PromptAs.
//
//	coach := ai.Fake[SalesCoach](app.Context(), "Ask for the close.")
//	// ...
//	coach.AssertPrompted(t, "Analyze this transcript")
func Fake[A Agent](ctx context.Context, responses ...any) *AgentFake {
	return install[A](ctx, &AgentFake{responses: responses})
}

// FakeFunc makes every prompt to agents of type A return what respond
// returns for it, which may be any of [Fake]'s responses.
func FakeFunc[A Agent](ctx context.Context, respond func(FakePrompt) any) *AgentFake {
	return install[A](ctx, &AgentFake{respond: respond})
}

func install[A Agent](ctx context.Context, fake *AgentFake) *AgentFake {
	s, err := stateOf(ctx)
	if err != nil {
		panic(err)
	}
	s.fakes.mu.Lock()
	defer s.fakes.mu.Unlock()
	s.fakes.agents[reflect.TypeFor[A]()] = fake

	return fake
}

// PreventStrayPrompts makes prompts fail once the fake's responses run out.
func (f *AgentFake) PreventStrayPrompts() *AgentFake {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.strict = true

	return f
}

type fakeAnswer struct {
	response *Response
	err      error
}

// answer returns the fake answer for agent, if its type is faked.
func (f *fakes) answer(agent Agent, prompt string, schema *jsonschema.Schema) (fakeAnswer, bool) {
	f.mu.Lock()
	fake, ok := f.agents[reflect.TypeOf(agent)]
	f.mu.Unlock()
	if !ok {
		return fakeAnswer{}, false
	}

	return fake.next(FakePrompt{Agent: agent, Prompt: prompt}, schema), true
}

func (f *AgentFake) next(p FakePrompt, schema *jsonschema.Schema) fakeAnswer {
	f.mu.Lock()
	index := len(f.prompts)
	f.prompts = append(f.prompts, p)
	var response any
	switch {
	case f.respond != nil:
		response = f.respond(p)
	case index < len(f.responses):
		response = f.responses[index]
	}
	strict := f.strict
	f.mu.Unlock()

	if response == nil {
		if strict {
			return fakeAnswer{err: fmt.Errorf("ai: attempted prompt [%s] without a fake agent response", firstWords(p.Prompt))}
		}
		response = "Fake response for prompt: " + firstWords(p.Prompt)
		if schema != nil {
			response = json.RawMessage("{}")
		}
	}

	return fakeResponse(response)
}

func fakeResponse(response any) fakeAnswer {
	switch r := response.(type) {
	case error:
		return fakeAnswer{err: r}
	case *Response:
		return fakeAnswer{response: r}
	case string:
		return fakeAnswer{response: fakeText(r)}
	}
	encoded, err := json.Marshal(response)
	if err != nil {
		return fakeAnswer{err: fmt.Errorf("ai: encoding fake response: %w", err)}
	}

	return fakeAnswer{response: fakeText(string(encoded))}
}

func fakeText(text string) *Response {
	return &Response{Text: text, Steps: []Step{{Text: text, FinishReason: "stop"}}, Provider: "fake", Model: "fake"}
}

func firstWords(prompt string) string {
	words := strings.Fields(prompt)

	return strings.Join(words[:min(len(words), fakePromptWords)], " ")
}

// Prompts returns the prompts the fake received, in order.
func (f *AgentFake) Prompts() []FakePrompt {
	f.mu.Lock()
	defer f.mu.Unlock()

	return slices.Clone(f.prompts)
}

// AssertPrompted fails the test unless the agent received prompt.
func (f *AgentFake) AssertPrompted(t testing.TB, prompt string) {
	t.Helper()
	if !f.received(func(p FakePrompt) bool { return p.Prompt == prompt }) {
		t.Errorf("ai: the agent wasn't prompted with %q; it received %s", prompt, f.describe())
	}
}

// AssertPromptedFunc fails the test unless matches returns true for a prompt
// the agent received.
func (f *AgentFake) AssertPromptedFunc(t testing.TB, matches func(FakePrompt) bool) {
	t.Helper()
	if !f.received(matches) {
		t.Errorf("ai: no prompt the agent received matches; it received %s", f.describe())
	}
}

// AssertNotPrompted fails the test if the agent received prompt.
func (f *AgentFake) AssertNotPrompted(t testing.TB, prompt string) {
	t.Helper()
	if f.received(func(p FakePrompt) bool { return p.Prompt == prompt }) {
		t.Errorf("ai: the agent was prompted with %q", prompt)
	}
}

// AssertPromptedTimes fails the test unless the agent received times prompts.
func (f *AgentFake) AssertPromptedTimes(t testing.TB, times int) {
	t.Helper()
	if got := len(f.Prompts()); got != times {
		t.Errorf("ai: the agent was prompted %d times, want %d", got, times)
	}
}

// AssertNeverPrompted fails the test if the agent received any prompt.
func (f *AgentFake) AssertNeverPrompted(t testing.TB) {
	t.Helper()
	if prompts := f.Prompts(); len(prompts) > 0 {
		t.Errorf("ai: the agent was prompted %d times, want none", len(prompts))
	}
}

func (f *AgentFake) received(matches func(FakePrompt) bool) bool {
	return slices.ContainsFunc(f.Prompts(), matches)
}

func (f *AgentFake) describe() string {
	prompts := f.Prompts()
	if len(prompts) == 0 {
		return "no prompts"
	}
	quoted := make([]string, 0, len(prompts))
	for _, p := range prompts {
		quoted = append(quoted, fmt.Sprintf("%q", p.Prompt))
	}

	return strings.Join(quoted, ", ")
}
