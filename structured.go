package ai

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"

	"github.com/google/jsonschema-go/jsonschema"
)

// PromptAs prompts agent for structured output and decodes it into T, a
// struct whose fields are the output's properties, the counterpart of a
// laravel/ai agent implementing HasStructuredOutput. The schema the model must
// follow is inferred from T as [NewTool] infers a tool's.
//
//	type Score struct {
//		Feedback string `json:"feedback"`
//		Score    int    `json:"score" jsonschema:"From 1 to 10"`
//	}
//
//	score, response, err := ai.PromptAs[Score](ctx, SalesCoach{}, "Analyze this transcript...")
func PromptAs[T any](ctx context.Context, agent Agent, prompt string, opts ...Option) (T, *Response, error) {
	var out T
	schema, err := jsonschema.For[T](nil)
	if err != nil {
		return out, nil, fmt.Errorf("ai: can't infer a schema from %T: %w", out, err)
	}
	response, err := run(ctx, agent, prompt, schema, opts, nil)
	if err != nil {
		return out, response, err
	}
	if err := json.Unmarshal([]byte(jsonOf(response.Text)), &out); err != nil {
		return out, response, fmt.Errorf("ai: the model's structured output isn't valid JSON for %T: %w", out, err)
	}

	return out, response, nil
}

// jsonOf returns the JSON in text, without the Markdown code fence some models
// wrap it in.
func jsonOf(text string) string {
	text = strings.TrimSpace(text)
	if rest, ok := strings.CutPrefix(text, "```"); ok {
		rest = strings.TrimPrefix(rest, "json")
		text = strings.TrimSpace(strings.TrimSuffix(strings.TrimSpace(rest), "```"))
	}

	return text
}
