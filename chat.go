package ai

import (
	"context"
	"encoding/json"

	"go.laravel.com/httpclient"
)

// chatGateway speaks the Chat Completions API that DeepSeek, Groq, Mistral,
// Ollama, OpenRouter, and other OpenAI-compatible servers offer.
type chatGateway struct{}

type chatToolCall struct {
	ID       string `json:"id"`
	Type     string `json:"type"`
	Function struct {
		Name      string `json:"name"`
		Arguments string `json:"arguments"`
	} `json:"function"`
}

type chatReply struct {
	Choices []struct {
		FinishReason string `json:"finish_reason"`
		Message      struct {
			Content   string         `json:"content"`
			ToolCalls []chatToolCall `json:"tool_calls"`
		} `json:"message"`
	} `json:"choices"`
	Usage struct {
		PromptTokens        int `json:"prompt_tokens"`
		CompletionTokens    int `json:"completion_tokens"`
		PromptTokensDetails struct {
			CachedTokens int `json:"cached_tokens"`
		} `json:"prompt_tokens_details"`
	} `json:"usage"`
}

func (chatGateway) step(ctx context.Context, req *stepRequest) (*stepResult, error) {
	res, err := chatClient(req).Post(ctx, req.config.URL+"/chat/completions")
	if err := providerError(req.provider, res, err); err != nil {
		return nil, err
	}
	reply, err := res.JSON[chatReply]()
	if err != nil {
		return nil, err
	}

	step := Step{Raw: res, Usage: Usage{
		InputTokens: reply.Usage.PromptTokens, OutputTokens: reply.Usage.CompletionTokens,
		CacheReadTokens: reply.Usage.PromptTokensDetails.CachedTokens,
	}}
	if len(reply.Choices) > 0 {
		choice := reply.Choices[0]
		step.Text, step.FinishReason = choice.Message.Content, choice.FinishReason
		for _, call := range choice.Message.ToolCalls {
			step.ToolCalls = append(step.ToolCalls, ToolCall{ID: call.ID, Name: call.Function.Name, Arguments: json.RawMessage(call.Function.Arguments)})
		}
	}

	return &stepResult{step: step}, nil
}

// chatClient is the client for one request to the Chat Completions API. It
// sends a key only when the provider has one, as local servers need none.
func chatClient(req *stepRequest) *httpclient.Client {
	client := httpclient.Headers(req.config.Headers).Timeout(req.options.Timeout).JSON(chatBody(req))
	if req.config.Key != "" {
		return client.Token(req.config.Key)
	}

	return client
}

func chatBody(req *stepRequest) map[string]any {
	body := map[string]any{"model": req.model, "messages": chatMessages(req.instructions, req.messages)}
	if req.stream {
		body["stream"] = true
		body["stream_options"] = map[string]any{"include_usage": true}
	}
	if len(req.tools) > 0 {
		tools := make([]map[string]any, 0, len(req.tools))
		for _, tool := range req.tools {
			tools = append(tools, map[string]any{"type": "function", "function": map[string]any{
				"name": tool.Name(), "description": tool.Description(), "parameters": tool.Schema(),
			}})
		}
		body["tools"], body["tool_choice"] = tools, "auto"
	}
	if req.schema != nil {
		body["response_format"] = map[string]any{"type": "json_schema", "json_schema": map[string]any{
			"name": "schema_definition", "schema": req.schema,
		}}
	}
	if req.options.MaxTokens > 0 {
		body["max_tokens"] = req.options.MaxTokens
	}
	if req.options.Temperature != nil {
		body["temperature"] = *req.options.Temperature
	}
	if req.options.TopP != nil {
		body["top_p"] = *req.options.TopP
	}

	return body
}

func chatMessages(instructions string, messages []Message) []map[string]any {
	var mapped []map[string]any
	if instructions != "" {
		mapped = append(mapped, map[string]any{"role": "system", "content": instructions})
	}
	for _, message := range messages {
		switch message.Role {
		case RoleUser:
			mapped = append(mapped, map[string]any{"role": "user", "content": message.Content})
		case RoleAssistant:
			m := map[string]any{"role": "assistant", "content": message.Content}
			if len(message.ToolCalls) > 0 {
				calls := make([]map[string]any, 0, len(message.ToolCalls))
				for _, call := range message.ToolCalls {
					calls = append(calls, map[string]any{"id": call.ID, "type": "function", "function": map[string]any{
						"name": call.Name, "arguments": string(objectOrEmpty(call.Arguments)),
					}})
				}
				m["tool_calls"] = calls
			}
			mapped = append(mapped, m)
		case RoleTool:
			for _, result := range message.ToolResults {
				mapped = append(mapped, map[string]any{"role": "tool", "tool_call_id": result.ID, "content": result.Result})
			}
		}
	}

	return mapped
}
