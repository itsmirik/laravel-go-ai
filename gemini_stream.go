package ai

import (
	"context"
	"encoding/json"
	"fmt"
	"maps"
	"slices"
	"strings"
)

// geminiEvent is one event of a streamed interaction.
type geminiEvent struct {
	EventType   string             `json:"event_type"`
	Index       int                `json:"index"`
	Step        map[string]any     `json:"step"`
	Delta       map[string]any     `json:"delta"`
	Interaction *geminiInteraction `json:"interaction"`
	Status      string             `json:"status"`
	Usage       geminiUsage        `json:"usage"`
	Errors      []geminiError      `json:"errors"`
	Error       *geminiError       `json:"error"`
}

// geminiDeltaFields are the delta keys that build up text rather than set
// a step's field.
var geminiDeltaFields = map[string]bool{"type": true, "text": true, "content": true}

// geminiSteps gathers a stream's steps by index.
type geminiSteps struct {
	steps     map[int]map[string]any
	arguments map[int]*strings.Builder
}

func (geminiGateway) stream(ctx context.Context, req *stepRequest, delta func(string) error) (*stepResult, error) {
	body, err := openStream(ctx, req.provider, geminiClient(req), req.config.URL+"/interactions?alt=sse")
	if err != nil {
		return nil, err
	}
	defer body.Close()

	gathered := geminiSteps{steps: map[int]map[string]any{}, arguments: map[int]*strings.Builder{}}
	var final geminiInteraction
	err = readEvents(body, func(event geminiEvent) (bool, error) {
		if event.EventType == "error" || event.Error != nil {
			e := geminiError{Code: "unknown_error", Message: "unknown error"}
			if event.Error != nil {
				e = *event.Error
			}

			return false, &ProviderError{Provider: req.provider, Message: fmt.Sprintf("[%s] %s", e.Code, e.Message)}
		}
		if event.EventType == "interaction.completed" {
			final = geminiInteraction{Status: event.Status, Usage: event.Usage, Errors: event.Errors}
			if event.Interaction != nil {
				final = *event.Interaction
			}

			return true, nil
		}

		return false, gathered.add(event, delta)
	})
	if err != nil {
		return nil, err
	}
	if err := geminiFailure(req.provider, final.Status, final.Errors); err != nil {
		return nil, err
	}
	raw, err := gathered.raw()
	if err != nil {
		return nil, err
	}
	step, err := geminiParse(raw)
	if err != nil {
		return nil, err
	}
	step.Usage, step.FinishReason = final.Usage.usage(), final.Status

	return &stepResult{step: step}, nil
}

// add applies one event to the step at its index, passing text on to delta.
func (g *geminiSteps) add(event geminiEvent, delta func(string) error) error {
	step := g.steps[event.Index]
	if step == nil {
		step = map[string]any{}
		g.steps[event.Index] = step
	}
	maps.Copy(step, event.Step)
	if event.Delta == nil {
		return nil
	}
	for key, value := range event.Delta {
		if !geminiDeltaFields[key] {
			step[key] = value
		}
	}
	switch event.Delta["type"] {
	case "text":
		text, _ := event.Delta["text"].(string)
		appendStepText(step, "model_output", "content", text)

		return delta(text)
	case "thought", "thought_summary":
		appendStepText(step, "thought", "summary", geminiThoughtText(event.Delta))
	case "arguments_delta":
		if _, ok := step["type"]; !ok {
			step["type"] = "function_call"
		}
		partial := g.arguments[event.Index]
		if partial == nil {
			partial = &strings.Builder{}
			g.arguments[event.Index] = partial
		}
		chunk, _ := event.Delta["arguments"].(string)
		partial.WriteString(chunk)
	}

	return nil
}

// raw returns the gathered steps in order, as Gemini would have sent them
// whole.
func (g *geminiSteps) raw() ([]json.RawMessage, error) {
	raw := make([]json.RawMessage, 0, len(g.steps))
	for _, index := range slices.Sorted(maps.Keys(g.steps)) {
		step := maps.Clone(g.steps[index])
		if partial, ok := g.arguments[index]; ok {
			step["arguments"] = objectOrEmpty(validJSON(partial.String()))
		}
		encoded, err := json.Marshal(step)
		if err != nil {
			return nil, err
		}
		raw = append(raw, encoded)
	}

	return raw, nil
}

// appendStepText adds text to the first text block under key, giving the
// step kind as its type when it has none.
func appendStepText(step map[string]any, kind, key, text string) {
	if _, ok := step["type"]; !ok {
		step["type"] = kind
	}
	previous := ""
	if blocks, ok := step[key].([]any); ok && len(blocks) > 0 {
		if block, ok := blocks[0].(map[string]any); ok {
			previous, _ = block["text"].(string)
		}
	}
	step[key] = []any{map[string]any{"type": "text", "text": previous + text}}
}

// geminiThoughtText is a thought delta's text, which a summary nests one
// level deeper.
func geminiThoughtText(delta map[string]any) string {
	if content, ok := delta["content"].(map[string]any); ok {
		text, _ := content["text"].(string)

		return text
	}
	text, _ := delta["text"].(string)

	return text
}

// validJSON returns text as raw JSON, or nil when it isn't valid, as for
// arguments a stream cut off.
func validJSON(text string) json.RawMessage {
	if !json.Valid([]byte(text)) {
		return nil
	}

	return json.RawMessage(text)
}
