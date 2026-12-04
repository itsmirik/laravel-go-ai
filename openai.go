package ai

import (
	"context"
	"encoding/json"
	"strings"

	"go.laravel.com/httpclient"
)

// openAIGateway speaks OpenAI's Responses API, which xAI also serves. Each
// step sends the whole conversation, without stored responses.
type openAIGateway struct{}

type openAIReply struct {
	Model  string `json:"model"`
	Status string `json:"status"`
	Output []struct {
		Type      string `json:"type"`
		CallID    string `json:"call_id"`
		Name      string `json:"name"`
		Arguments string `json:"arguments"`
		Content   []struct {
			Type string `json:"type"`
			Text string `json:"text"`
		} `json:"content"`
	} `json:"output"`
	Usage struct {
		InputTokens        int `json:"input_tokens"`
		OutputTokens       int `json:"output_tokens"`
		InputTokensDetails struct {
			CachedTokens int `json:"cached_tokens"`
		} `json:"input_tokens_details"`
	} `json:"usage"`
}

func (openAIGateway) step(ctx context.Context, req *stepRequest) (*stepResult, error) {
	res, err := openAIClient(req).Post(ctx, req.config.URL+"/responses")
	if err := providerError(req.provider, res, err); err != nil {
		return nil, err
	}
	reply, err := res.JSON[openAIReply]()
	if err != nil {
		return nil, err
	}

	step := Step{FinishReason: reply.Status, Raw: res, Usage: Usage{
		InputTokens: reply.Usage.InputTokens, OutputTokens: reply.Usage.OutputTokens,
		CacheReadTokens: reply.Usage.InputTokensDetails.CachedTokens,
	}}
	var text strings.Builder
	for _, item := range reply.Output {
		switch item.Type {
		case "message":
			for _, part := range item.Content {
				if part.Type == "output_text" {
					text.WriteString(part.Text)
				}
			}
		case "function_call":
			step.ToolCalls = append(step.ToolCalls, ToolCall{ID: item.CallID, Name: item.Name, Arguments: json.RawMessage(item.Arguments)})
		}
	}
	step.Text = text.String()

	return &stepResult{step: step}, nil
}

// openAIClient is the client for one request to the Responses API.
func openAIClient(req *stepRequest) *httpclient.Client {
	return httpclient.Token(req.config.Key).
		Headers(req.config.Headers).
		Timeout(req.options.Timeout).
		JSON(openAIBody(req))
}

func openAIBody(req *stepRequest) map[string]any {
	body := map[string]any{
		"model": req.model,
		"input": openAIInput(req.instructions, req.messages),
		"store": false,
	}
	if req.stream {
		body["stream"] = true
	}
	if len(req.tools) > 0 {
		tools := make([]map[string]any, 0, len(req.tools))
		for _, tool := range req.tools {
			tools = append(tools, map[string]any{
				"type": "function", "name": tool.Name(), "description": tool.Description(),
				"strict": false, "parameters": tool.Schema(),
			})
		}
		body["tools"], body["tool_choice"] = tools, "auto"
	}
	if req.schema != nil {
		body["text"] = map[string]any{"format": map[string]any{
			"type": "json_schema", "name": "schema_definition", "schema": req.schema, "strict": false,
		}}
	}
	if req.options.MaxTokens > 0 {
		body["max_output_tokens"] = req.options.MaxTokens
	}
	if req.options.Temperature != nil {
		body["temperature"] = *req.options.Temperature
	}
	if req.options.TopP != nil {
		body["top_p"] = *req.options.TopP
	}

	return body
}

func openAIInput(instructions string, messages []Message) []map[string]any {
	var input []map[string]any
	if instructions != "" {
		input = append(input, map[string]any{"role": "system", "content": instructions})
	}
	for _, message := range messages {
		switch message.Role {
		case RoleUser:
			input = append(input, map[string]any{"role": "user", "content": []map[string]any{{"type": "input_text", "text": message.Content}}})
		case RoleAssistant:
			for _, call := range message.ToolCalls {
				input = append(input, map[string]any{
					"type": "function_call", "call_id": call.ID, "name": call.Name, "arguments": string(objectOrEmpty(call.Arguments)),
				})
			}
			if message.Content != "" {
				input = append(input, map[string]any{"role": "assistant", "content": []map[string]any{{"type": "output_text", "text": message.Content}}})
			}
		case RoleTool:
			for _, result := range message.ToolResults {
				input = append(input, map[string]any{"type": "function_call_output", "call_id": result.ID, "output": result.Result})
			}
		}
	}

	return input
}
