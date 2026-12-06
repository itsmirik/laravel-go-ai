package ai

import (
	"context"
	"time"
)

// Agent is an assistant with instructions, such as a sales coach or a support
// bot, the counterpart of a laravel/ai class implementing Agent. Prompt it
// with [Prompt], [PromptAs], or [Stream].
//
// An agent may also implement [Conversational], [HasTools], and [Configured].
type Agent interface {
	// Instructions returns the system prompt the agent follows.
	Instructions() string
}

// Conversational is an agent that loads the conversation so far, such as
// from the database.
type Conversational interface {
	Messages(ctx context.Context) ([]Message, error)
}

// HasTools is an agent that may call tools.
type HasTools interface {
	Tools() []Tool
}

// Configured is an agent with its own provider, model, or limits, the
// counterpart of laravel/ai's agent attributes such as #[Provider] and
// #[MaxSteps].
type Configured interface {
	Options() Options
}

// Options choose how an agent is prompted. Zero fields use the defaults.
type Options struct {
	// Provider names the provider to use, such as anthropic. It defaults to
	// the package's Default.
	Provider string
	// Model names the model. It defaults to the provider's text model.
	Model string
	// UseCheapestModel and UseSmartestModel choose the provider's cheapest
	// or most capable model when Model is empty.
	UseCheapestModel, UseSmartestModel bool
	// Failover lists the providers to try, in order, when the previous one
	// is rate limited, overloaded, or out of credits.
	Failover []Target
	// MaxSteps bounds the requests one prompt makes while the model calls
	// tools. It defaults to 1.5 per tool, at most 25, or 5 without tools.
	MaxSteps int
	// MaxTokens bounds the tokens the model may generate.
	MaxTokens int
	// Temperature and TopP tune sampling, when set.
	Temperature, TopP *float64
	// Timeout bounds each request. It defaults to 60 seconds.
	Timeout time.Duration
}

// Target is a provider, and optionally the model to use with it.
type Target struct {
	Provider string
	Model    string
}

// Option changes how one prompt runs.
type Option func(*promptOptions)

// promptOptions are an agent's options with the prompt's changes applied.
type promptOptions struct {
	Options
	messages []Message
	tools    []Tool
	toolsSet bool
	then     []func(*Response)
	// dimensions is the vector size [Embed] asks for.
	dimensions   int
	conversation *conversation
}

// Then calls fn with the whole response once a [Stream] or
// [StreamResponse] finishes, like laravel/ai's ->then().
func Then(fn func(*Response)) Option {
	return func(o *promptOptions) { o.then = append(o.then, fn) }
}

// WithProvider uses provider for this prompt.
func WithProvider(provider string) Option {
	return func(o *promptOptions) { o.Provider = provider }
}

// WithModel uses model for this prompt.
func WithModel(model string) Option {
	return func(o *promptOptions) { o.Model = model }
}

// WithTimeout bounds each request of this prompt.
func WithTimeout(timeout time.Duration) Option {
	return func(o *promptOptions) { o.Timeout = timeout }
}

// WithMaxSteps bounds the requests of this prompt.
func WithMaxSteps(steps int) Option {
	return func(o *promptOptions) { o.MaxSteps = steps }
}

// WithMaxTokens bounds the tokens of each answer.
func WithMaxTokens(tokens int) Option {
	return func(o *promptOptions) { o.MaxTokens = tokens }
}

// WithTemperature sets the sampling temperature.
func WithTemperature(temperature float64) Option {
	return func(o *promptOptions) { o.Temperature = &temperature }
}

// WithFailover tries targets, in order, when the provider fails over.
func WithFailover(targets ...Target) Option {
	return func(o *promptOptions) { o.Failover = targets }
}

// WithMessages sends messages before the prompt, such as a history posted
// by a frontend. Conversational agents load their own history instead.
func WithMessages(messages ...Message) Option {
	return func(o *promptOptions) { o.messages = append(o.messages, messages...) }
}

// WithTools replaces the agent's tools for this prompt.
func WithTools(tools ...Tool) Option {
	return func(o *promptOptions) { o.tools, o.toolsSet = tools, true }
}

// AnonymousAgent is an agent made on the spot with [NewAgent].
type AnonymousAgent struct {
	instructions string
	tools        []Tool
	options      Options
}

// NewAgent returns an agent with instructions and tools, without declaring a
// type, the counterpart of laravel/ai's agent() function.
func NewAgent(instructions string, tools ...Tool) *AnonymousAgent {
	return &AnonymousAgent{instructions: instructions, tools: tools}
}

// WithOptions returns a copy of the agent that uses options.
func (a *AnonymousAgent) WithOptions(options Options) *AnonymousAgent {
	c := *a
	c.options = options

	return &c
}

func (a *AnonymousAgent) Instructions() string { return a.instructions }
func (a *AnonymousAgent) Tools() []Tool        { return a.tools }
func (a *AnonymousAgent) Options() Options     { return a.options }
