package ai

import (
	"cmp"
	"context"
	"encoding/json"
	"regexp"
	"strings"

	"go.laravel.com/httpclient"
)

const (
	anthropicVersion          = "2023-06-01"
	anthropicDefaultMaxTokens = 64000
	// structuredOutputTool is the tool laravel/ai asks Claude to call for
	// structured output when native structured output is off.
	structuredOutputTool = "output_structured_data"
)

// anthropicSampling matches the models that still accept temperature and
// top_p, as laravel/ai checks them.
var anthropicSampling = regexp.MustCompile(`^claude-(3-|(opus|sonnet|haiku)-4(-[0-6])?(-\d{8})?$)`)

// anthropicGateway speaks Anthropic's Messages API.
type anthropicGateway struct{}

type anthropicBlock struct {
	Type      string          `json:"type"`
	Text      string          `json:"text,omitempty"`
	ID        string          `json:"id,omitempty"`
	Name      string          `json:"name,omitempty"`
	Input     json.RawMessage `json:"input,omitempty"`
	ToolUseID string          `json:"tool_use_id,omitempty"`
	Content   string          `json:"content,omitempty"`
	IsError   bool            `json:"is_error,omitempty"`
}

type anthropicMessage struct {
	Role    string           `json:"role"`
	Content []anthropicBlock `json:"content"`
}

type anthropicReply struct {
	Model      string           `json:"model"`
	Content    []anthropicBlock `json:"content"`
	StopReason string           `json:"stop_reason"`
	Usage      struct {
		InputTokens              int `json:"input_tokens"`
		OutputTokens             int `json:"output_tokens"`
		CacheReadInputTokens     int `json:"cache_read_input_tokens"`
		CacheCreationInputTokens int `json:"cache_creation_input_tokens"`
	} `json:"usage"`
}

func (anthropicGateway) step(ctx context.Context, req *stepRequest) (*stepResult, error) {
	res, err := anthropicClient(req).Post(ctx, req.config.URL+"/messages")
	if err := providerError(req.provider, res, err); err != nil {
		return nil, err
	}
	reply, err := res.JSON[anthropicReply]()
	if err != nil {
		return nil, err
	}

	step := Step{FinishReason: reply.StopReason, Raw: res, Usage: Usage{
		InputTokens: reply.Usage.InputTokens, OutputTokens: reply.Usage.OutputTokens,
		CacheReadTokens: reply.Usage.CacheReadInputTokens, CacheWriteTokens: reply.Usage.CacheCreationInputTokens,
	}}
	var text strings.Builder
	for _, block := range reply.Content {
		switch {
		case block.Type == "text":
			text.WriteString(block.Text)
		case block.Type == "tool_use" && block.Name == structuredOutputTool:
			text.Write(block.Input)
		case block.Type == "tool_use":
			step.ToolCalls = append(step.ToolCalls, ToolCall{ID: block.ID, Name: block.Name, Arguments: block.Input})
		}
	}
	step.Text = text.String()

	return &stepResult{step: step}, nil
}

// anthropicClient is the client for one request to the Messages API.
func anthropicClient(req *stepRequest) *httpclient.Client {
	return httpclient.Headers(map[string]string{
		"x-api-key":         req.config.Key,
		"anthropic-version": anthropicVersion,
	}).
		Headers(req.config.Headers).
		Timeout(req.options.Timeout).
		JSON(anthropicBody(req))
}

func anthropicBody(req *stepRequest) map[string]any {
	body := map[string]any{
		"model":      req.model,
		"messages":   anthropicMessages(req.messages),
		"max_tokens": cmp.Or(req.options.MaxTokens, anthropicDefaultMaxTokens),
	}
	if req.instructions != "" {
		body["system"] = req.instructions
	}
	if req.stream {
		body["stream"] = true
	}
	tools := make([]map[string]any, 0, len(req.tools))
	for _, tool := range req.tools {
		tools = append(tools, map[string]any{"name": tool.Name(), "description": tool.Description(), "input_schema": tool.Schema()})
	}
	if req.schema != nil {
		body["output_config"] = map[string]any{"format": map[string]any{"type": "json_schema", "schema": req.schema}}
	}
	if len(tools) > 0 {
		body["tools"] = tools
		body["tool_choice"] = map[string]string{"type": "auto"}
	}
	if anthropicSampling.MatchString(req.model) {
		if req.options.Temperature != nil {
			body["temperature"] = *req.options.Temperature
		} else if req.options.TopP != nil {
			body["top_p"] = *req.options.TopP
		}
	}

	return body
}

func anthropicMessages(messages []Message) []anthropicMessage {
	mapped := make([]anthropicMessage, 0, len(messages))
	for _, message := range messages {
		switch message.Role {
		case RoleUser:
			mapped = append(mapped, anthropicMessage{Role: "user", Content: []anthropicBlock{{Type: "text", Text: message.Content}}})
		case RoleAssistant:
			var content []anthropicBlock
			if message.Content != "" {
				content = append(content, anthropicBlock{Type: "text", Text: message.Content})
			}
			for _, call := range message.ToolCalls {
				content = append(content, anthropicBlock{Type: "tool_use", ID: call.ID, Name: call.Name, Input: objectOrEmpty(call.Arguments)})
			}
			if len(content) > 0 {
				mapped = append(mapped, anthropicMessage{Role: "assistant", Content: content})
			}
		case RoleTool:
			content := make([]anthropicBlock, 0, len(message.ToolResults))
			for _, result := range message.ToolResults {
				content = append(content, anthropicBlock{Type: "tool_result", ToolUseID: result.ID, Content: result.Result, IsError: result.Failed})
			}
			mapped = append(mapped, anthropicMessage{Role: "user", Content: content})
		}
	}

	return mapped
}

// objectOrEmpty returns arguments, or an empty JSON object when there are
// none, since providers reject null tool input.
func objectOrEmpty(arguments json.RawMessage) json.RawMessage {
	if len(arguments) == 0 || string(arguments) == "null" || string(arguments) == "[]" {
		return json.RawMessage("{}")
	}

	return arguments
}
