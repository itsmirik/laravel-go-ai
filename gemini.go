package ai

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"

	"go.laravel.com/httpclient"
)

// geminiGateway speaks Gemini's Interactions API, as laravel/ai does. Each
// step sends the whole conversation, replaying the model's own steps, such
// as thoughts with their signatures, exactly as Gemini returned them.
type geminiGateway struct{}

// geminiStep is one step of an interaction. Raw keeps it as Gemini sent it,
// for replay.
type geminiStep struct {
	Type      string          `json:"type"`
	ID        string          `json:"id"`
	Name      string          `json:"name"`
	Arguments json.RawMessage `json:"arguments"`
	Content   []struct {
		Text string `json:"text"`
	} `json:"content"`
}

type geminiUsage struct {
	TotalInputTokens   int `json:"total_input_tokens"`
	TotalOutputTokens  int `json:"total_output_tokens"`
	TotalThoughtTokens int `json:"total_thought_tokens"`
	TotalCachedTokens  int `json:"total_cached_tokens"`
}

// usage counts thought tokens as output, as laravel/ai does.
func (u geminiUsage) usage() Usage {
	return Usage{
		InputTokens: u.TotalInputTokens, OutputTokens: u.TotalOutputTokens + u.TotalThoughtTokens,
		CacheReadTokens: u.TotalCachedTokens,
	}
}

type geminiError struct {
	Code    string `json:"code"`
	Message string `json:"message"`
}

type geminiInteraction struct {
	Status string            `json:"status"`
	Steps  []json.RawMessage `json:"steps"`
	Usage  geminiUsage       `json:"usage"`
	Errors []geminiError     `json:"errors"`
}

// geminiRequestSteps are the step types a request sends, never replayed.
var geminiRequestSteps = map[string]bool{"user_input": true, "function_result": true}

func (geminiGateway) step(ctx context.Context, req *stepRequest) (*stepResult, error) {
	res, err := geminiClient(req).Post(ctx, req.config.URL+"/interactions")
	if err := providerError(req.provider, res, err); err != nil {
		return nil, err
	}
	reply, err := res.JSON[geminiInteraction]()
	if err != nil {
		return nil, err
	}
	if err := geminiFailure(req.provider, reply.Status, reply.Errors); err != nil {
		return nil, err
	}
	step, err := geminiParse(reply.Steps)
	if err != nil {
		return nil, err
	}
	step.Raw, step.Usage, step.FinishReason = res, reply.Usage.usage(), reply.Status

	return &stepResult{step: step}, nil
}

// geminiFailure is the error for an interaction that failed or was
// cancelled.
func geminiFailure(provider, status string, errs []geminiError) error {
	if status != "failed" && status != "cancelled" {
		return nil
	}
	message := "the interaction didn't complete"
	if len(errs) > 0 {
		message = fmt.Sprintf("[%s] %s", errs[0].Code, errs[0].Message)
	}

	return &ProviderError{Provider: provider, Message: message}
}

// geminiParse reads an interaction's steps into a [Step].
func geminiParse(raw []json.RawMessage) (Step, error) {
	var step Step
	var text strings.Builder
	for _, item := range raw {
		var parsed geminiStep
		if err := json.Unmarshal(item, &parsed); err != nil {
			return Step{}, err
		}
		if !geminiRequestSteps[parsed.Type] {
			step.replay = append(step.replay, item)
		}
		switch parsed.Type {
		case "model_output":
			for _, part := range parsed.Content {
				text.WriteString(part.Text)
			}
		case "function_call":
			step.ToolCalls = append(step.ToolCalls, ToolCall{ID: parsed.ID, Name: parsed.Name, Arguments: objectOrEmpty(parsed.Arguments)})
		}
	}
	step.Text = text.String()

	return step, nil
}

// geminiClient is the client for one request to the Interactions API.
func geminiClient(req *stepRequest) *httpclient.Client {
	return httpclient.Headers(map[string]string{"x-goog-api-key": req.config.Key}).
		Headers(req.config.Headers).
		Timeout(req.options.Timeout).
		JSON(geminiBody(req))
}

func geminiBody(req *stepRequest) map[string]any {
	body := map[string]any{"model": req.model, "input": geminiInput(req.messages), "store": false}
	if req.instructions != "" {
		body["system_instruction"] = req.instructions
	}
	if req.stream {
		body["stream"] = true
	}
	if len(req.tools) > 0 {
		tools := make([]map[string]any, 0, len(req.tools))
		for _, tool := range req.tools {
			tools = append(tools, map[string]any{
				"type": "function", "name": tool.Name(), "description": tool.Description(),
				"parameters": geminiSchema(tool.Schema()),
			})
		}
		body["tools"] = tools
	}
	if req.schema != nil {
		body["response_format"] = map[string]any{"type": "text", "mime_type": "application/json", "schema": req.schema}
	}
	config := map[string]any{}
	if req.options.MaxTokens > 0 {
		config["max_output_tokens"] = req.options.MaxTokens
	}
	if req.options.Temperature != nil {
		config["temperature"] = *req.options.Temperature
	}
	if req.options.TopP != nil {
		config["top_p"] = *req.options.TopP
	}
	if len(config) > 0 {
		body["generation_config"] = config
	}

	return body
}

func geminiInput(messages []Message) []any {
	var input []any
	for _, message := range messages {
		switch message.Role {
		case RoleUser:
			input = append(input, map[string]any{"type": "user_input", "content": []map[string]any{{"type": "text", "text": message.Content}}})
		case RoleAssistant:
			input = append(input, geminiAssistant(message)...)
		case RoleTool:
			for _, result := range message.ToolResults {
				input = append(input, map[string]any{
					"type": "function_result", "name": result.Name, "call_id": result.ID,
					"result": []map[string]any{{"type": "text", "text": result.Result}},
				})
			}
		}
	}

	return input
}

// geminiAssistant replays an assistant turn: Gemini's own steps when the
// message has them, else steps rebuilt from its text and tool calls.
func geminiAssistant(message Message) []any {
	var steps []any
	if len(message.replay) > 0 {
		for _, step := range message.replay {
			steps = append(steps, step)
		}

		return steps
	}
	if message.Content != "" {
		steps = append(steps, map[string]any{"type": "model_output", "content": []map[string]any{{"type": "text", "text": message.Content}}})
	}
	for _, call := range message.ToolCalls {
		steps = append(steps, map[string]any{"type": "function_call", "id": call.ID, "name": call.Name, "arguments": objectOrEmpty(call.Arguments)})
	}

	return steps
}

// geminiSchema returns a tool's schema the way Gemini accepts it: without
// additionalProperties, and with a nullable type as one type plus nullable.
func geminiSchema(schema any) any {
	encoded, err := json.Marshal(schema)
	if err != nil {
		return schema
	}
	var decoded any
	if json.Unmarshal(encoded, &decoded) != nil {
		return schema
	}

	return geminiClean(decoded)
}

func geminiClean(value any) any {
	switch v := value.(type) {
	case map[string]any:
		cleaned := make(map[string]any, len(v))
		for key, item := range v {
			if key != "additionalProperties" {
				cleaned[key] = geminiClean(item)
			}
		}
		if types, ok := v["type"].([]any); ok {
			if rest := withoutNull(types); len(rest) == 1 && len(types) == 2 {
				cleaned["type"], cleaned["nullable"] = rest[0], true
			}
		}

		return cleaned
	case []any:
		cleaned := make([]any, len(v))
		for i, item := range v {
			cleaned[i] = geminiClean(item)
		}

		return cleaned
	}

	return value
}

func withoutNull(types []any) []any {
	var rest []any
	for _, t := range types {
		if t != "null" {
			rest = append(rest, t)
		}
	}

	return rest
}
