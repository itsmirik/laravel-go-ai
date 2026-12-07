package ai

import (
	"cmp"
	"context"
	"fmt"
	"math"
	"time"

	"github.com/google/jsonschema-go/jsonschema"
)

const (
	defaultTimeout     = 60 * time.Second
	maxDefaultSteps    = 25
	stepsWithoutTools  = 5
	stepsPerToolFactor = 1.5
)

// gateway sends one step of a prompt to a provider's API, whole or as a
// stream whose text it passes to delta as it arrives.
type gateway interface {
	step(ctx context.Context, req *stepRequest) (*stepResult, error)
	stream(ctx context.Context, req *stepRequest, delta func(string) error) (*stepResult, error)
}

// stepRequest is everything one step sends.
type stepRequest struct {
	provider     string
	config       Provider
	model        string
	instructions string
	messages     []Message
	tools        []Tool
	// schema asks for structured output matching it, when set.
	schema  *jsonschema.Schema
	options Options
	// stream asks the provider to stream its answer.
	stream bool
}

// stepResult is what one step got back.
type stepResult struct {
	step Step
}

// gateways are the drivers the package speaks.
var gateways = map[string]gateway{
	"anthropic":         anthropicGateway{},
	"openai":            openAIGateway{},
	"openai-compatible": chatGateway{},
	"gemini":            geminiGateway{},
}

// Prompt sends prompt to agent and returns its answer, calling the agent's
// tools as the model asks, the counterpart of laravel/ai's $agent->prompt().
//
//	response, err := ai.Prompt(ctx, SalesCoach{}, "Analyze this transcript...")
func Prompt(ctx context.Context, agent Agent, prompt string, opts ...Option) (*Response, error) {
	return run(ctx, agent, prompt, nil, opts, nil)
}

// run prompts agent, failing over between targets, and asks for structured
// output matching schema when it is set. With send, it streams the answer's
// events to send.
func run(ctx context.Context, agent Agent, prompt string, schema *jsonschema.Schema, opts []Option, send func(StreamEvent) error) (*Response, error) {
	options := resolveOptions(agent, opts)
	open, stored, err := openConversation(ctx, agent, options)
	if err != nil {
		return nil, err
	}
	messages := func() ([]Message, error) {
		if open != nil {
			return append(stored, UserMessage(prompt)), nil
		}
		earlier, err := history(ctx, agent, options)

		return append(earlier, UserMessage(prompt)), err
	}
	response, out, err := generate(ctx, agent, prompt, schema, options, messages, send)
	if err != nil {
		return nil, err
	}
	if open != nil {
		if response, err = remember(ctx, open, prompt, response); err != nil {
			return nil, err
		}
	}

	return finish(out, response, options)
}

// generate answers messages with the agent's fake, or with its provider and
// failover targets. messages is only called when no fake answers. It
// returns the emitter that streamed the answer, for [finish].
func generate(ctx context.Context, agent Agent, prompt string, schema *jsonschema.Schema, options promptOptions, messages func() ([]Message, error), send func(StreamEvent) error) (*Response, *emitter, error) {
	s, err := stateOf(ctx)
	if err != nil {
		return nil, nil, err
	}
	if faked, ok := s.fakes.answer(agent, prompt, schema); ok {
		return faked.response, &emitter{send: send}, faked.err
	}
	if _, ok := agent.(Conversational); ok && options.conversation != nil {
		return nil, nil, fmt.Errorf("ai: %T loads its own messages, so it can't also be a remembered conversation", agent)
	}
	conversation, err := messages()
	if err != nil {
		return nil, nil, err
	}
	tools := toolsFor(agent, options)
	targets := append([]Target{{Provider: options.Provider, Model: options.Model}}, options.Failover...)
	var lastErr error
	for _, target := range targets {
		out := &emitter{send: send}
		response, err := runOn(ctx, s.config, target, agent.Instructions(), conversation, tools, schema, options.Options, out)
		if err == nil {
			return response, out, nil
		}
		if !failsOver(err) || out.started {
			return nil, nil, err
		}
		lastErr = err
	}

	return nil, nil, lastErr
}

// toolsFor returns the tools the agent may call in this prompt.
func toolsFor(agent Agent, options promptOptions) []Tool {
	if options.toolsSet {
		return options.tools
	}
	if withTools, ok := agent.(HasTools); ok {
		return withTools.Tools()
	}

	return options.tools
}

// finish ends a streamed response and calls its Then callbacks.
func finish(out *emitter, response *Response, options promptOptions) (*Response, error) {
	if !out.streaming() {
		return response, nil
	}
	if err := out.delta(textOnlyIfUnsent(out, response)); err != nil {
		return nil, err
	}
	if err := out.finish(response); err != nil {
		return nil, err
	}
	for _, then := range options.then {
		then(response)
	}

	return response, nil
}

// textOnlyIfUnsent returns response's text when nothing streamed it, as for
// a faked answer.
func textOnlyIfUnsent(out *emitter, response *Response) string {
	if out.started {
		return ""
	}

	return response.Text
}

// resolveOptions merges the agent's options with the prompt's.
func resolveOptions(agent Agent, opts []Option) promptOptions {
	var options promptOptions
	if configured, ok := agent.(Configured); ok {
		options.Options = configured.Options()
	}
	for _, opt := range opts {
		opt(&options)
	}

	return options
}

// history returns the conversation before the prompt.
func history(ctx context.Context, agent Agent, options promptOptions) ([]Message, error) {
	conversational, ok := agent.(Conversational)
	if !ok {
		return append([]Message{}, options.messages...), nil
	}
	if len(options.messages) > 0 {
		return nil, fmt.Errorf("ai: %T loads its own messages, so it can't also take WithMessages", agent)
	}

	return conversational.Messages(ctx)
}

// runOn runs the step loop against one provider.
func runOn(ctx context.Context, cfg Config, target Target, instructions string, messages []Message, tools []Tool, schema *jsonschema.Schema, options Options, out *emitter) (*Response, error) {
	name := cmp.Or(target.Provider, cfg.Default)
	provider, ok := cfg.Providers[name]
	if !ok {
		return nil, fmt.Errorf("ai: no provider is named %q", name)
	}
	gw, ok := gateways[provider.Driver]
	if !ok {
		return nil, fmt.Errorf("ai: provider %q uses driver %q, which this package doesn't support yet", name, provider.Driver)
	}
	if err := checkKey(name, provider); err != nil {
		return nil, err
	}
	model := cmp.Or(target.Model, chooseModel(provider.Models, options))
	if model == "" {
		return nil, fmt.Errorf("ai: provider %q has no default model: choose one with WithModel", name)
	}
	options.Timeout = cmp.Or(options.Timeout, defaultTimeout)
	out.provider, out.model = name, model

	response := &Response{Provider: name, Model: model}
	conversation := append([]Message{}, messages...)
	for range maxSteps(options, tools) {
		req := &stepRequest{
			provider: name, config: provider, model: model, instructions: instructions,
			messages: conversation, tools: tools, schema: schema, options: options, stream: out.streaming(),
		}
		result, err := sendStep(ctx, gw, req, out)
		if err != nil {
			return nil, err
		}
		step := result.step
		for _, call := range step.ToolCalls {
			if err := out.emit(StreamEvent{Type: EventToolCall, ToolCall: &call}); err != nil {
				return nil, err
			}
			if pending := approvalFor(ctx, tools, call); pending != nil {
				response.PendingApprovals = append(response.PendingApprovals, *pending)

				continue
			}
			toolResult := runTool(ctx, tools, call)
			if err := out.emit(StreamEvent{Type: EventToolResult, ToolResult: &toolResult}); err != nil {
				return nil, err
			}
			step.ToolResults = append(step.ToolResults, toolResult)
		}
		response.Steps = append(response.Steps, step)
		response.Usage = response.Usage.add(step.Usage)
		response.Text, response.Raw = step.Text, step.Raw
		if len(step.ToolCalls) == 0 || len(response.PendingApprovals) > 0 {
			break // A pending approval pauses the run until Resume.
		}
		conversation = append(conversation,
			Message{Role: RoleAssistant, Content: step.Text, ToolCalls: step.ToolCalls, replay: step.replay},
			Message{Role: RoleTool, ToolResults: step.ToolResults},
		)
	}

	return response, nil
}

// sendStep sends one step, streamed when out streams.
func sendStep(ctx context.Context, gw gateway, req *stepRequest, out *emitter) (*stepResult, error) {
	if out.streaming() {
		return gw.stream(ctx, req, out.delta)
	}

	return gw.step(ctx, req)
}

// chooseModel returns the model options ask for among models.
func chooseModel(models Models, options Options) string {
	switch {
	case options.UseCheapestModel:
		return cmp.Or(models.Cheapest, models.Text)
	case options.UseSmartestModel:
		return cmp.Or(models.Smartest, models.Text)
	}

	return models.Text
}

// maxSteps returns the step budget: the agent's, else 1.5 per tool up to
// 25, else 5.
func maxSteps(options Options, tools []Tool) int {
	if options.MaxSteps > 0 {
		return options.MaxSteps
	}
	if len(tools) == 0 {
		return stepsWithoutTools
	}

	return min(int(math.Round(float64(len(tools))*stepsPerToolFactor)), maxDefaultSteps)
}
