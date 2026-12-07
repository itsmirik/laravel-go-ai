# Laravel AI SDK for Go

[![Go Reference](https://pkg.go.dev/badge/github.com/itsmirik/laravel-go-ai.svg)](https://pkg.go.dev/github.com/itsmirik/laravel-go-ai)
[![Tests](https://github.com/itsmirik/laravel-go-ai/actions/workflows/test.yml/badge.svg)](https://github.com/itsmirik/laravel-go-ai/actions/workflows/test.yml)

Build AI agents with tools, structured output, streaming, and embeddings in your [Laravel for Go](https://laravel.com/go) application, across Anthropic, OpenAI, Gemini, and OpenAI-compatible providers. It is a port of [laravel/ai](https://github.com/laravel/ai), the Laravel AI SDK.

```go
type SalesCoach struct{}

func (SalesCoach) Instructions() string { return "You are a sales coach." }

response, err := ai.Prompt(ctx, SalesCoach{}, "Analyze this sales transcript...")
```

> [!WARNING]
> Laravel for Go is in beta, and so is this package. It is a community package, not affiliated with the Laravel team. Pin a version and expect changes before v1.

## Installation

```shell
go get github.com/itsmirik/laravel-go-ai
```

Requires Go 1.27 and Laravel for Go v0.1. Add the package in `bootstrap/app.go`:

```go
laravel.Options{
	Packages: []laravel.Package{ai.New()},
}
```

## Configuration

The package reads the same environment variables as laravel/ai:

| Provider | Driver | Key | URL override |
|---|---|---|---|
| `anthropic` | Anthropic Messages API | `ANTHROPIC_API_KEY` | `ANTHROPIC_URL` |
| `openai` | OpenAI Responses API | `OPENAI_API_KEY` | `OPENAI_URL` |
| `gemini` | Gemini Interactions API | `GEMINI_API_KEY` | `GEMINI_URL` |
| `xai` | Responses API | `XAI_API_KEY` | `XAI_URL` |
| `deepseek`, `groq`, `mistral`, `ollama`, `openrouter` | Chat Completions API | `<NAME>_API_KEY` | `<NAME>_URL` |

`AI_DEFAULT_PROVIDER` picks the provider agents use (default `openai`), and `AI_DEFAULT_EMBEDDINGS_PROVIDER` the one embeddings use (default `openai`). Each provider comes with laravel/ai's default, cheapest, and smartest models.

Change anything else in code, such as an OpenAI-compatible server of your own:

```go
ai.New().Configure(func(cfg *ai.Config) {
	cfg.Providers["lmstudio"] = ai.Provider{
		Driver: "openai-compatible",
		URL:    "http://localhost:1234/v1",
		Models: ai.Models{Text: "qwen3.5-9b", Embeddings: "text-embedding-qwen3-embedding-0.6b"},
	}
})
```

## Agents

An agent is any type with an `Instructions` method. Optional methods add more:

```go
type SalesCoach struct{ User *models.User }

func (SalesCoach) Instructions() string { return "You are a sales coach." }

// Tools lets the model call your code.
func (SalesCoach) Tools() []ai.Tool { return []ai.Tool{closeRate} }

// Options sets the provider, model, and limits.
func (SalesCoach) Options() ai.Options {
	return ai.Options{Provider: "anthropic", UseSmartestModel: true, MaxSteps: 10}
}

// Messages loads the conversation so far, such as from your database.
func (c SalesCoach) Messages(ctx context.Context) ([]ai.Message, error) {
	return loadHistory(ctx, c.User)
}
```

Prompt it, changing options for one prompt if you need to:

```go
response, err := ai.Prompt(ctx, SalesCoach{User: user}, "How do I close this deal?",
	ai.WithProvider("openai"),
	ai.WithModel("gpt-6-luna"),
	ai.WithTimeout(2*time.Minute),
)
fmt.Println(response.Text, response.Usage.InputTokens)
```

For a one-off agent, skip the type:

```go
response, err := ai.Prompt(ctx, ai.NewAgent("You translate to French."), "Good morning")
```

## Conversations

Store a conversation in the database and continue it later, as laravel/ai's `RemembersConversations` does. Add the migration once; it creates laravel/ai's own `agent_conversations` and `agent_conversation_messages` tables:

```go
Migrations: append(migrations.All, ai.ConversationsMigration),
```

Start a conversation for a user, and continue it with the ID the response carries:

```go
response, err := ai.Prompt(ctx, agents.SalesCoach{}, "Help me open the call.", ai.ForUser(user))
id := response.ConversationID

response, err = ai.Prompt(ctx, agents.SalesCoach{}, "And if they say it's too expensive?", ai.Continue(id, user))
```

- `ai.ContinueLastConversation(user)` continues the user's newest conversation with that agent, or starts one.
- `ai.ContinueOrStart(id, user)` continues `id`, or starts a conversation when `id` is empty, such as from a request.
- `ai.ForParticipant(team)` works for any model with an integer `ID`.

Each prompt sends the newest 100 stored messages, tool calls and results included. `Continue` returns `ai.ErrConversationNotOwned` for someone else's conversation and `ai.ErrConversationNotFound` for an unknown ID, so an ID taken from a request is safe to pass. Faked agents are remembered too, so tests see stored conversations. A conversation's title is its first prompt cut to 50 characters; laravel/ai can also ask the model for a title, which isn't ported yet.

## Tools

A tool's input is a struct. Its fields become the JSON schema the model sees, and a `Rules` method adds Laravel validation:

```go
type CloseRateInput struct {
	Team string `json:"team" jsonschema:"The sales team, such as enterprise or smb"`
}

func (in *CloseRateInput) Rules() validation.Rules {
	return validation.For(in, rule.Field(&in.Team, rule.Required, rule.In("enterprise", "smb")))
}

var closeRate = ai.NewTool("close_rate", "Returns a team's close rate this quarter.",
	func(ctx context.Context, in CloseRateInput) (string, error) {
		return fmt.Sprintf("%s closes 23%% of deals.", in.Team), nil
	})
```

The model calls tools until it answers, up to `MaxSteps` requests (by default 1.5 per tool, at most 25, as in laravel/ai). Invalid arguments, unknown tools, and errors go back to the model as text so it can correct itself: a failing tool returns `"The tool call failed: <error>"` instead of failing the prompt.

### Tool approvals

Wrap a tool so the run pauses before calling it until a person decides, as laravel/ai's approvable tools do:

```go
refund := ai.RequireApproval(tools.Refund(), "Refunds move real money.")

// Or only for some calls:
refund = ai.RequireApprovalIf(tools.Refund(), func(ctx context.Context, in tools.RefundInput) (string, bool) {
	return "Refunds over $100 need approval.", in.Amount > 100
})
```

A paused response lists `PendingApprovals` (id, tool, arguments, reason); other tools in the same step still run. Show them to the user, then resume the stored conversation with their decisions:

```go
response, err := ai.Resume(ctx, agents.Support{}, ai.Decisions{
	"toolu_1": ai.Approve(),
	// ai.Reject("Refunds need a manager."), ai.Edit(map[string]any{"amount": 10}),
}, ai.Continue(conversationID, user))
```

`ai.ApproveAll()` and `ai.RejectAll(reason)` decide every pending call; the key `"*"` decides the rest. A rejection with a reason is sent to the model, which continues; a rejection without one ends the turn without asking the model again. Decisions that don't match the pending calls return an `*ai.ApprovalMismatchError` listing them. Resuming needs a [stored conversation](#conversations), and the paused turn is stored as laravel/ai stores it (`paused`, then completed in place). Streaming a resumed run isn't supported yet: `Resume` returns the whole response.

## Structured output

`PromptAs` asks for JSON matching a struct and decodes it:

```go
type Score struct {
	Feedback string `json:"feedback" jsonschema:"What to improve"`
	Score    int    `json:"score" jsonschema:"From 1 to 10"`
}

score, response, err := ai.PromptAs[Score](ctx, SalesCoach{}, "Score this transcript...")
```

## Streaming

`Stream` yields the answer as it arrives. The last event carries the whole response:

```go
for event, err := range ai.Stream(ctx, SalesCoach{}, "Analyze this transcript...") {
	if err != nil {
		return err
	}
	switch event.Type {
	case ai.EventTextDelta:
		fmt.Print(event.Delta)
	case ai.EventStreamEnd:
		log.Println(event.Response.Usage)
	}
}
```

`StreamResponse` sends it to the browser as server-sent events in laravel/ai's format (`stream_start`, `text_delta`, `tool_call`, `tool_result`, `stream_end`, then `[DONE]`):

```go
route.Post("/chat", func(r *web.Request) *web.Response {
	return ai.StreamResponse(r, SalesCoach{}, r.FormValue("prompt"),
		ai.Then(func(response *ai.Response) { saveAnswer(r, response) }))
})
```

## Failover

When a provider is rate limited, overloaded, or out of credits, the prompt moves to the next one:

```go
response, err := ai.Prompt(ctx, SalesCoach{}, "Hi",
	ai.WithFailover(ai.Target{Provider: "anthropic"}, ai.Target{Provider: "gemini"}))
```

Other errors don't fail over. Check them with `errors.Is(err, ai.ErrRateLimited)`, `ai.ErrProviderOverloaded`, `ai.ErrInsufficientCredits`, or `ai.ErrInvalidAPIKey`, or read the `*ai.ProviderError`.

## Embeddings

```go
response, err := ai.Embed(ctx, []string{"Napa Valley has great wine.", "Laravel is a framework."},
	ai.WithDimensions(1536))
vectors := response.Embeddings // one []float64 per input
```

Embeddings work with OpenAI, Gemini, and the OpenAI-compatible providers.

## Testing

Fake an agent type and no request reaches a provider:

```go
func TestCoach(t *testing.T) {
	app := laraveltest.New(t, options)
	coach := ai.Fake[SalesCoach](app.Context(), "Ask for the close.")

	app.Post("/coach", url.Values{"prompt": {"Help"}}).AssertOK()

	coach.AssertPrompted(t, "Help")
	coach.AssertPromptedTimes(t, 1)
}
```

A fake answers with its responses in order: strings, values for `PromptAs`, `*ai.Response`, or errors. After that it answers `"Fake response for prompt: ..."`, unless `PreventStrayPrompts` makes extra prompts fail. `FakeFunc` answers from the prompt, and streams of faked agents stream the fake answer.

```go
embeddings := ai.FakeEmbeddings(app.Context())
// ...
embeddings.AssertGenerated(t, func(p ai.EmbeddingsPrompt) bool { return p.Contains("Laravel") })
```

To test against the real gateways instead, fake the HTTP client with `httpclienttest`.

## Compared with laravel/ai

Covered: agents, tools, structured output, streaming, failover, embeddings, stored conversations, tool approvals, and fakes. Not ported yet: queueing and broadcasting, images, audio, transcription, reranking, files and vector stores, provider tools such as web search, sub-agents, and middleware.

A few things work differently:

- OpenAI and Gemini requests send the whole conversation each step with `store: false`, instead of continuing a stored response.
- A faked `PromptAs` without a response returns the zero value instead of generated sample data.
- Ollama is reached through its OpenAI-compatible API.

## Example

[`examples/coach`](examples/coach) is a small application with an agent, a tool, and a streaming route:

```shell
ANTHROPIC_API_KEY=... AI_DEFAULT_PROVIDER=anthropic go run ./examples/coach serve
curl -N 'localhost:8000/coach/stream?prompt=How+do+I+close+a+deal'
```

## License

MIT
