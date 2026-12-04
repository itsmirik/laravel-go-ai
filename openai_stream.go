package ai

import (
	"context"
	"encoding/json"
	"strings"
)

// openAIEvent is one event of a streamed Responses API answer.
type openAIEvent struct {
	Type  string `json:"type"`
	Delta string `json:"delta"`
	Item  struct {
		Type      string `json:"type"`
		CallID    string `json:"call_id"`
		Name      string `json:"name"`
		Arguments string `json:"arguments"`
	} `json:"item"`
	Response struct {
		Status string `json:"status"`
		Usage  struct {
			InputTokens        int `json:"input_tokens"`
			OutputTokens       int `json:"output_tokens"`
			InputTokensDetails struct {
				CachedTokens int `json:"cached_tokens"`
			} `json:"input_tokens_details"`
		} `json:"usage"`
		Error struct {
			Message string `json:"message"`
		} `json:"error"`
	} `json:"response"`
	Message string `json:"message"`
}

func (openAIGateway) stream(ctx context.Context, req *stepRequest, delta func(string) error) (*stepResult, error) {
	body, err := openStream(ctx, req.provider, openAIClient(req), req.config.URL+"/responses")
	if err != nil {
		return nil, err
	}
	defer body.Close()

	var step Step
	var text strings.Builder
	err = readEvents(body, func(event openAIEvent) (bool, error) {
		switch event.Type {
		case "response.output_text.delta":
			text.WriteString(event.Delta)

			return false, delta(event.Delta)
		case "response.output_item.done":
			if event.Item.Type == "function_call" {
				step.ToolCalls = append(step.ToolCalls, ToolCall{ID: event.Item.CallID, Name: event.Item.Name, Arguments: json.RawMessage(event.Item.Arguments)})
			}
		case "response.completed", "response.incomplete":
			usage := event.Response.Usage
			step.FinishReason = event.Response.Status
			step.Usage = Usage{InputTokens: usage.InputTokens, OutputTokens: usage.OutputTokens, CacheReadTokens: usage.InputTokensDetails.CachedTokens}

			return true, nil
		case "response.failed":
			return false, &ProviderError{Provider: req.provider, Message: event.Response.Error.Message}
		case "error":
			return false, &ProviderError{Provider: req.provider, Message: event.Message}
		}

		return false, nil
	})
	if err != nil {
		return nil, err
	}
	step.Text = text.String()

	return &stepResult{step: step}, nil
}
