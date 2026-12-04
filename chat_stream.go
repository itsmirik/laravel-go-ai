package ai

import (
	"cmp"
	"context"
	"encoding/json"
	"maps"
	"slices"
	"strings"
)

// chatChunk is one chunk of a streamed Chat Completions answer.
type chatChunk struct {
	Choices []struct {
		FinishReason string `json:"finish_reason"`
		Delta        struct {
			Content   string `json:"content"`
			ToolCalls []struct {
				Index    int    `json:"index"`
				ID       string `json:"id"`
				Function struct {
					Name      string `json:"name"`
					Arguments string `json:"arguments"`
				} `json:"function"`
			} `json:"tool_calls"`
		} `json:"delta"`
	} `json:"choices"`
	Usage *struct {
		PromptTokens        int `json:"prompt_tokens"`
		CompletionTokens    int `json:"completion_tokens"`
		PromptTokensDetails struct {
			CachedTokens int `json:"cached_tokens"`
		} `json:"prompt_tokens_details"`
	} `json:"usage"`
	Error *struct {
		Message string `json:"message"`
	} `json:"error"`
}

// chatPartialCall is a tool call still arriving.
type chatPartialCall struct {
	id, name  string
	arguments strings.Builder
}

func (chatGateway) stream(ctx context.Context, req *stepRequest, delta func(string) error) (*stepResult, error) {
	body, err := openStream(ctx, req.provider, chatClient(req), req.config.URL+"/chat/completions")
	if err != nil {
		return nil, err
	}
	defer body.Close()

	var step Step
	var text strings.Builder
	calls := map[int]*chatPartialCall{}
	err = readEvents(body, func(chunk chatChunk) (bool, error) {
		if chunk.Error != nil {
			return false, &ProviderError{Provider: req.provider, Message: chunk.Error.Message}
		}
		if chunk.Usage != nil {
			step.Usage = Usage{
				InputTokens: chunk.Usage.PromptTokens, OutputTokens: chunk.Usage.CompletionTokens,
				CacheReadTokens: chunk.Usage.PromptTokensDetails.CachedTokens,
			}
		}
		for _, choice := range chunk.Choices {
			if choice.FinishReason != "" {
				step.FinishReason = choice.FinishReason
			}
			for _, call := range choice.Delta.ToolCalls {
				partial := calls[call.Index]
				if partial == nil {
					partial = &chatPartialCall{}
					calls[call.Index] = partial
				}
				partial.id = cmp.Or(call.ID, partial.id)
				partial.name = cmp.Or(call.Function.Name, partial.name)
				partial.arguments.WriteString(call.Function.Arguments)
			}
			text.WriteString(choice.Delta.Content)
			if err := delta(choice.Delta.Content); err != nil {
				return false, err
			}
		}

		return false, nil
	})
	if err != nil {
		return nil, err
	}
	step.Text = text.String()
	for _, index := range slices.Sorted(maps.Keys(calls)) {
		call := calls[index]
		step.ToolCalls = append(step.ToolCalls, ToolCall{ID: call.id, Name: call.name, Arguments: json.RawMessage(call.arguments.String())})
	}

	return &stepResult{step: step}, nil
}
