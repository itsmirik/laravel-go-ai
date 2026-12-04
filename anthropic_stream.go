package ai

import (
	"context"
	"encoding/json"
	"strings"
)

// anthropicEvent is one event of a streamed Messages API answer.
type anthropicEvent struct {
	Type    string `json:"type"`
	Index   int    `json:"index"`
	Message struct {
		Usage anthropicUsage `json:"usage"`
	} `json:"message"`
	ContentBlock anthropicBlock `json:"content_block"`
	Delta        struct {
		Type        string `json:"type"`
		Text        string `json:"text"`
		PartialJSON string `json:"partial_json"`
		StopReason  string `json:"stop_reason"`
	} `json:"delta"`
	Usage anthropicUsage `json:"usage"`
	Error struct {
		Type    string `json:"type"`
		Message string `json:"message"`
	} `json:"error"`
}

type anthropicUsage struct {
	InputTokens              int `json:"input_tokens"`
	OutputTokens             int `json:"output_tokens"`
	CacheReadInputTokens     int `json:"cache_read_input_tokens"`
	CacheCreationInputTokens int `json:"cache_creation_input_tokens"`
}

// anthropicPartial is a content block still arriving.
type anthropicPartial struct {
	block anthropicBlock
	input strings.Builder
}

func (anthropicGateway) stream(ctx context.Context, req *stepRequest, delta func(string) error) (*stepResult, error) {
	body, err := openStream(ctx, req.provider, anthropicClient(req), req.config.URL+"/messages")
	if err != nil {
		return nil, err
	}
	defer body.Close()

	var step Step
	var text strings.Builder
	blocks := map[int]*anthropicPartial{}
	err = readEvents(body, func(event anthropicEvent) (bool, error) {
		switch event.Type {
		case "message_start":
			step.Usage = Usage{
				InputTokens: event.Message.Usage.InputTokens, OutputTokens: event.Message.Usage.OutputTokens,
				CacheReadTokens: event.Message.Usage.CacheReadInputTokens, CacheWriteTokens: event.Message.Usage.CacheCreationInputTokens,
			}
		case "content_block_start":
			blocks[event.Index] = &anthropicPartial{block: event.ContentBlock}
		case "content_block_delta":
			return false, anthropicDelta(event, blocks[event.Index], &text, delta)
		case "content_block_stop":
			anthropicBlockDone(blocks[event.Index], &step, &text)
		case "message_delta":
			step.FinishReason = event.Delta.StopReason
			step.Usage.OutputTokens = event.Usage.OutputTokens
		case "message_stop":
			return true, nil
		case "error":
			return false, anthropicStreamError(req.provider, event)
		}

		return false, nil
	})
	if err != nil {
		return nil, err
	}
	step.Text = text.String()

	return &stepResult{step: step}, nil
}

// anthropicDelta adds a delta to its block, passing text on to delta.
func anthropicDelta(event anthropicEvent, partial *anthropicPartial, text *strings.Builder, delta func(string) error) error {
	switch event.Delta.Type {
	case "text_delta":
		text.WriteString(event.Delta.Text)

		return delta(event.Delta.Text)
	case "input_json_delta":
		if partial != nil {
			partial.input.WriteString(event.Delta.PartialJSON)
		}
	}

	return nil
}

// anthropicBlockDone records a finished tool_use block as a tool call, or
// as text when it is the structured output tool.
func anthropicBlockDone(partial *anthropicPartial, step *Step, text *strings.Builder) {
	if partial == nil || partial.block.Type != "tool_use" {
		return
	}
	input := objectOrEmpty(json.RawMessage(partial.input.String()))
	if partial.block.Name == structuredOutputTool {
		text.Write(input)

		return
	}
	step.ToolCalls = append(step.ToolCalls, ToolCall{ID: partial.block.ID, Name: partial.block.Name, Arguments: input})
}

// anthropicStreamError is the [ProviderError] for an error event.
func anthropicStreamError(provider string, event anthropicEvent) error {
	e := &ProviderError{Provider: provider, Message: event.Error.Message}
	switch event.Error.Type {
	case "overloaded_error", "api_error":
		e.kind = ErrProviderOverloaded
	case "rate_limit_error":
		e.kind = ErrRateLimited
	}
	if e.kind == nil {
		e.Message = event.Error.Type + ": " + e.Message
	}

	return e
}
